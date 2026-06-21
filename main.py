import sys
import os
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "python"))

from nerstudio.server.api_server import run_server


def main():
    parser = argparse.ArgumentParser(description="NeRStudio: NeRF 3D Reconstruction & Editing System")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    args = parser.parse_args()
    print(f"[NeRStudio] Starting server on http://{args.host}:{args.port}")
    run_server(args.host, args.port)


if __name__ == "__main__":
    main()
