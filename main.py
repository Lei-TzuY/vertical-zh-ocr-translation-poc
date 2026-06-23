"""Fully local Traditional Chinese vertical OCR -> translation pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

from src.config import Settings
from src.local_ollama import clean_segments_with_ollama, translate_segments_with_ollama
from src.output_writer import write_local_outputs
from src.pipeline_models import EnginePageResult
from src.utils import die, load_pages, log


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="完全本地：繁中直排舊書 OCR + cleaned Chinese + English draft",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input", "-i", required=True,
        help="輸入 PDF、圖片，或裝有圖片的資料夾（例：input/sample.pdf）",
    )
    p.add_argument(
        "--mode",
        "-m",
        default="all",
        choices=["paddle", "surya", "qwen-vl", "compare", "all"],
        help="執行模式：paddle / surya / qwen-vl / compare / all",
    )
    p.add_argument("--output", "-o", default="output", help="輸出資料夾")
    p.add_argument(
        "--preprocess",
        default="auto",
        choices=["auto", "none", "light", "full"],
        help="PaddleOCR 影像前處理強度（預設 auto）",
    )
    p.add_argument("--dpi", type=int, default=300, help="PDF 轉圖解析度")
    p.add_argument(
        "--primary",
        choices=["paddle", "surya", "qwen-vl"],
        default="qwen-vl",
        help="translation/bilingual/ocr_cleaned_zh.md 使用的主 engine",
    )
    p.add_argument(
        "--no-llm-clean",
        action="store_true",
        help="不使用本地 Ollama qwen3.5:27b 清理 OCR，只做保守清理",
    )
    p.add_argument(
        "--no-translate",
        action="store_true",
        help="不使用本地 Ollama 翻譯，只輸出 OCR/cleaned/comparison",
    )
    p.add_argument(
        "--llm-gate",
        action="store_true",
        help="用本地 Ollama 追加 OCR sanity check（較慢；預設關閉）",
    )
    return p.parse_args(argv)


def _selected_engines(mode: str) -> list[str]:
    if mode == "all" or mode == "compare":
        return ["paddle", "surya", "qwen-vl"]
    return [mode]


def _run_engines(
    engines: list[str],
    pages: List[Path],
    output_dir: Path,
    settings: Settings,
    args: argparse.Namespace,
) -> Dict[str, List[EnginePageResult]]:
    results: Dict[str, List[EnginePageResult]] = {}
    if "paddle" in engines:
        from src.paddle_pipeline import run_paddle

        results["paddle"] = run_paddle(
            pages,
            output_dir=output_dir,
            settings=settings,
            preprocess_level=args.preprocess,
            use_llm_gate=args.llm_gate,
        )
    if "surya" in engines:
        from src.surya_pipeline import run_surya

        results["surya"] = run_surya(pages, output_dir=output_dir, settings=settings)
    if "qwen-vl" in engines:
        from src.qwen_vl_pipeline import run_qwen_vl

        results["qwen-vl"] = run_qwen_vl(pages, output_dir=output_dir, settings=settings)
    return results


def _primary_engine(
    requested: str, mode: str, engine_results: Dict[str, List[EnginePageResult]]
) -> str:
    if mode in ("paddle", "surya", "qwen-vl"):
        return mode
    if requested in engine_results:
        return requested
    return next(iter(engine_results.keys()), requested)


def _all_pages(engine_results: Dict[str, List[EnginePageResult]]) -> List[EnginePageResult]:
    pages: List[EnginePageResult] = []
    for engine_pages in engine_results.values():
        pages.extend(engine_pages)
    return pages


def main(argv=None) -> int:
    args = parse_args(argv)
    settings = Settings.load()
    pages = load_pages(args.input, dpi=args.dpi)
    if not pages:
        die("沒有可處理的頁面。")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    engines = _selected_engines(args.mode)
    log(f"[輸入] 共 {len(pages)} 頁；mode={args.mode}；engines={', '.join(engines)}")
    engine_results = _run_engines(engines, pages, output_dir, settings, args)
    if not engine_results:
        die("沒有任何本地 engine 被執行。")

    for page in _all_pages(engine_results):
        clean_segments_with_ollama(
            page.segments,
            settings,
            enabled=(not args.no_llm_clean and not page.error),
        )

    primary = _primary_engine(args.primary, args.mode, engine_results)
    translation_backend = "none"
    if not args.no_translate and primary in engine_results:
        for page in engine_results[primary]:
            backend = translate_segments_with_ollama(
                page.segments,
                settings,
                enabled=not page.error,
            )
            if backend != "none":
                translation_backend = backend
    elif args.no_translate:
        log("[Translate] --no-translate：略過本地翻譯。")

    write_local_outputs(
        output_dir=output_dir,
        pages_count=len(pages),
        engine_results=engine_results,
        primary_engine=primary,
        translation_backend=translation_backend,
        settings_summary={
            "ollama_host": settings.ollama_host,
            "ollama_text_model": settings.ollama_text_model,
            "qwen_vl_model": settings.qwen_vl_model,
            "paddle_lang": settings.paddle_lang,
            "paddle_ocr_version": settings.paddle_ocr_version,
            "preprocess": args.preprocess,
        },
        sources=[p.name for p in pages],
    )

    log("\n完成。請查看輸出資料夾：" + str(output_dir.resolve()))
    log("   - ocr_raw.md / ocr_cleaned_zh.md / translation_en.md")
    log("   - bilingual_comparison.md / ocr_error_report.md / manual_review_list.md")
    log("   - comparison_report.md / paddle_*.md / surya_*.md / qwen_vl_*.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
