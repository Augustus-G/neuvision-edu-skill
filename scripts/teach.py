"""Headless educational scanning, slide extraction and same-slide restoration."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2

HERE = Path(__file__).resolve().parent
# A standalone Skill can be invoked with Python's isolated mode (-I).
for root in (HERE, HERE.parent.parent.parent):
    if (root / "neuvision" / "scan_batch.py").is_file():
        sys.path.insert(0, str(root))
        break

from neuvision.io import write_image, write_json
from neuvision.scan_batch import add_scan_arguments, export_scans, run_scan


def video_pages(args):
    from neuvision.lecture_scan import scan_lecture, _source_stamp
    from neuvision.video import VideoOptions, _open_video, fuse_frames, sample_video

    dest = args.output_dir
    if dest.exists() or not args.input.is_file():
        raise ValueError("请使用本地录像和一个尚未创建的输出目录")
    stamp = _source_stamp(args.input)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        specs, times = [], []
        if args.task == "lecture":
            if args.board:
                from neuvision.board_scan import scan_board
                result = scan_board(args.input, ignore_footer=args.ignore_footer)
            else:
                result = scan_lecture(args.input, sensitivity=args.sensitivity, ignore_footer=args.ignore_footer)
            if stamp != _source_stamp(args.input) or result.source_stamp not in (None, stamp):
                raise ValueError("录像在分段时发生变化，请重新提取。")
            with _open_video(args.input, auto_rotate=True) as cam:
                if cam is None:
                    raise ValueError("无法读取视频")
                for n, page in enumerate(result.pages):
                    if page.duplicate_of is not None and not args.keep_repeats:
                        continue
                    if args.fusion or args.light:
                        from neuvision.lecture_frames import _restore_page
                        rgb, detail = _restore_page(cam, page, result.fps, 1920, args.fusion, args.light, None)
                    else:
                        if not cam.set(cv2.CAP_PROP_POS_FRAMES, page.best_frame) and round(cam.get(cv2.CAP_PROP_POS_FRAMES)) != page.best_frame:
                            raise ValueError("视频无法定位到指定帧")
                        ok, frame = cam.read()
                        if not ok:
                            raise ValueError(f"无法读取片段 {n+1} 的参考帧")
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        detail = dict(reference_frame=page.best_frame, accepted_frames=1, sample_frames=[page.best_frame])
                    path = stage / f"{n}.png"
                    write_image(path, rgb)
                    specs.append(dict(path=path, mode="original", crop="none"))
                    times.append(dict(page=len(specs), start_s=round(page.start_frame/result.fps, 3),
                                      end_s=round(page.end_frame/result.fps, 3),
                                      captured_s=round(detail["reference_frame"]/result.fps, 4),
                                      frame=detail["reference_frame"], source_segment=n+1,
                                      accepted_frames=detail["accepted_frames"], sample_frames=detail["sample_frames"]))
                    if args.light:
                        times[-1].update(screen_corners=detail["corners"], projection=detail["projection"])
            meta = {"segments": len(result.pages), "times": times, "light": args.light,
                    "board": args.board, "fusion": args.fusion,
                    "sensitivity": None if args.board else args.sensitivity, "ignore_footer": args.ignore_footer}
        else:
            options = VideoOptions(start=args.start, duration=args.duration, max_edge=1920, scale=1)
            frames, _ = sample_video(args.input, options)
            reference, _, rgb, details = fuse_frames(frames, options)
            from neuvision.paper import restore_projection, restore_screen
            rgb, projection = restore_screen(rgb, reference) if args.light else restore_projection(rgb)
            path = stage / "result.png"
            write_image(path, rgb)
            specs.append(dict(path=path, mode="color" if args.light and not projection["applied"] else "original", crop="none"))
            meta = {k: details[k] for k in ("reference_index", "accepted_frames", "warnings")}
            meta.update(projection=projection, sampled=len(frames), start_s=args.start, duration_s=args.duration)
            if "screen_corners" in projection:
                h, w = reference.shape[:2]
                if any(x <= 2 or y <= 2 or x >= w-3 or y >= h-3 for x, y in projection["screen_corners"]):
                    meta["warnings"].append("投影贴近取景边缘，请对照 reference.png 检查标题和四角。")
        if stamp != _source_stamp(args.input):
            raise ValueError("录像在读取期间发生变化，请重新提取。")
        output = stage / "out"
        report = export_scans(specs, output, ocr=args.ocr, max_edge=2400, verify_pages=True,
                              review_sheet=True, video=meta)
        if args.task == "slide":
            write_image(output / "reference.png", reference)
        write_json(output / "video.json", meta)
        output.rename(dest)
    return dict(pdf=str(dest / "scan.pdf"), pages=len(specs), line_count=report["line_count"],
                video=meta, review_sheet=report["review_sheet"], content_check=report["content_check"], scan_warnings=report["warnings"])


def main():
    parser = argparse.ArgumentParser(description="教学资料扫描与视频提取")
    sub = parser.add_subparsers(dest="task", required=True)
    add_scan_arguments(sub.add_parser("scan", help="讲义、试卷、笔记或板书照片"))
    lecture = sub.add_parser("lecture", help="从持续翻页的录像中整理讲义")
    lecture.add_argument("--sensitivity", choices=["normal", "low", "high", "stable"])
    lecture.add_argument("--ignore-footer", action="store_true")
    lecture.add_argument("--light", action="store_true", help="按页定位投影四角，可信时校正投影亮度，可与 --fusion 同用")
    lecture.add_argument("--keep-repeats", action="store_true")
    method = lecture.add_mutually_exclusive_group()
    method.add_argument("--fusion", action="store_true", help="从每个稳定片段内选取最多六帧配准融合")
    method.add_argument("--board", action="store_true", help="固定机位板书，保存擦板前和最后的清晰画面")
    slide = sub.add_parser("slide", help="同一静态课件的短视频融合")
    slide.add_argument("--start", type=float, default=0)
    slide.add_argument("--duration", type=float, default=8)
    slide.add_argument("--light", action="store_true", help="自动定位浅色投影并校正明暗，定位不可靠时保留整幅")
    for cmd in (lecture, slide):
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--output-dir", required=True, type=Path)
        cmd.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    if args.task == "lecture":
        if args.board and (args.sensitivity or args.keep_repeats or args.light):
            parser.error("板书留档不使用课件翻页参数，请移除 --sensitivity、--keep-repeats 和 --light。")
        args.sensitivity = args.sensitivity or "normal"
    try:
        result = run_scan(args) if args.task == "scan" else video_pages(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
