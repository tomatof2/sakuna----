"""Data preparation entry point. Model construction and training are user-owned."""
from runs.prepare_data import run
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--as-of', default='2026-11-03')
    args = parser.parse_args()
    run(as_of=args.as_of)
    from runs.tag_metadata import run as tag_metadata
    tag_metadata()
