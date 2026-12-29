"""Start the web app:  python -m lithoopt.web [--port 8000]   then open http://127.0.0.1:8000"""

import argparse

import uvicorn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer can connect")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    uvicorn.run("lithoopt.web.app:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
