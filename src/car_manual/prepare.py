"""Milestone 2: PDF -> blocks -> chunks -> vectors -> Chroma.

Run with: python -m car_manual.prepare            (your manual, from data/raw/)
      or: python -m car_manual.prepare --sample   (the invented sample manual)
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

from car_manual.chunk import make_chunks
from car_manual.config import DATA_DIR, Config, load_config
from car_manual.db import save_manual
from car_manual.extract import extract_blocks
from car_manual.llm import LocalLLM, OllamaError
from car_manual.sample import make_sample_manual
from car_manual.store import SyncResult, open_collection, sync_chunks


def collection_name(config: Config, sample: bool) -> str:
    """Name the model too, because vectors from different models cannot be compared."""
    model = config.embed_model.replace(":", "-").replace("/", "-")
    return f"{'sample' if sample else 'manual'}-{model}"


def find_manual(folder: Path) -> Path:
    pdfs = sorted(folder.glob("*.pdf"))
    if len(pdfs) != 1:
        raise FileNotFoundError(f"Expected exactly one PDF in {folder}, found {len(pdfs)}.")
    return pdfs[0]


def prepare(
    pdf_path: Path, name: str, config: Config, embed, data_dir: Path = DATA_DIR, on_progress=None
) -> SyncResult:
    blocks = extract_blocks(pdf_path)
    chunks = make_chunks(blocks, config.chunk_tokens, config.overlap_tokens)
    collection = open_collection(data_dir / "chroma", name)
    result = sync_chunks(collection, chunks, embed, on_progress)
    sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    save_manual(data_dir / "car_manual.db", name, pdf_path.name, sha256, len(chunks))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a manual for searching.")
    parser.add_argument("--sample", action="store_true", help="use the invented sample manual")
    args = parser.parse_args()
    config = load_config()
    started = time.perf_counter()

    try:
        if args.sample:
            pdf_path = make_sample_manual(DATA_DIR / "sample" / "sample_manual.pdf")
        else:
            pdf_path = find_manual(DATA_DIR / "raw")
        print(f"Preparing {pdf_path.name} ...")
        result = prepare(
            pdf_path,
            collection_name(config, args.sample),
            config,
            LocalLLM(config).embed_chunks,
            on_progress=lambda done, total: print(f"  embedded {done} of {total}", end="\r"),
        )
    except (FileNotFoundError, ValueError, OllamaError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if result.added:
        print()
    print(f"Added    : {result.added}")
    print(f"Unchanged: {result.unchanged}")
    print(f"Deleted  : {result.deleted}")
    print(f"Time     : {time.perf_counter() - started:.1f} seconds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
