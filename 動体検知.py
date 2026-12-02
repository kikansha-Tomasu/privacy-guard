"""Privacy Guard（覗き見防止・侵入者検知セキュリティアプリ）エントリーポイント。"""

from privacy_guard.cli import main, parse_args, run_cli  # noqa: F401

if __name__ == "__main__":
    run_cli()
