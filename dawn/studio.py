"""本机试聊页。仅绑定回环地址，单个工作线程持有模型，独立保存各个会话。"""

import argparse
import json
import os
import re
import secrets
import threading
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import Agent
from .memory import write_json
from .user_facts import MAX_REFERENCES, MAX_REFERENCE_TEXT, selected_turns

ROOT = Path(__file__).resolve().parents[1]
HTML = Path(__file__).with_name("studio.html")
SESSION = re.compile(r"[0-9a-f]{16}")
QUESTIONS = ("compliance", "continuation", "answer")
ANSWERS = ("Y", "N", "?")


def load_local():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from .llm import LocalLLM

    return LocalLLM(pause_v2=True)


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Studio:
    def __init__(self, directory, loader=load_local):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.loader = loader
        self.phase = "loading"
        self.error = self.pending = self.current = self.retry = ""
        self.marks = {}
        self.retry_refs = []
        self.pending_refs = []
        self.mark_error = ""
        self._headers = {}
        self.data = {"sessions": [], "messages": [], "state": {}, "turn": 0}
        self.job = self.executor.submit(self._load)

    def _load(self):
        try:
            self.llm = self.loader()
            with self.lock:
                unavailable = 0
                for sid in self._ids():
                    try:
                        self._activate(sid)
                        break
                    except RequestError:
                        unavailable += 1
                else:
                    self._activate()
                if unavailable:
                    self.error = f"有 {unavailable} 段最近的存档无法打开，原文件已保留。"
                self.phase = "ready"
        except Exception:
            traceback.print_exc()
            with self.lock:
                self.phase = "failed"
                self.error = "本机加载失败，请检查模型文件、存档和显存。详细原因在启动窗口。"

    def _ids(self):
        valid = [
            p
            for p in self.root.iterdir()
            if SESSION.fullmatch(p.name)
            and p.is_dir()
            and p.resolve().parent == self.root
            and (p / "memory.json").is_file()
        ]
        return [
            p.name for p in sorted(valid, key=lambda x: (x / "memory.json").stat().st_mtime_ns, reverse=True)
        ]

    def _activate(self, sid=None):
        sid = sid or secrets.token_hex(8)
        if not SESSION.fullmatch(sid) or (self.root / sid).resolve().parent != self.root:
            raise RequestError(404, "没有找到这段对话。")
        try:
            agent = Agent(self.llm, str(self.root / sid), use_templates=False)
            rows = agent.memory.items
            if (
                not isinstance(rows, list)
                or agent.turn != len(rows)
                or any(
                    not isinstance(r, dict)
                    or r.get("turn") != i
                    or not isinstance(r.get("user"), str)
                    or not isinstance(r.get("reply"), str)
                    for i, r in enumerate(rows, 1)
                )
            ):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise RequestError(422, "这段存档暂时无法打开，已保留原文件。") from exc
        self.current, self.agent = sid, agent
        self.error = self.pending = self.retry = ""
        self.retry_refs = []
        self.pending_refs = []
        self._read_marks()
        self._refresh()

    def _read_marks(self):
        """试聊判读独立于对话。判读文件异常时仍可使用原聊天，禁止覆盖原判读。"""
        self.marks, self.mark_error = {}, ""
        path = self.root / self.current / "ratings.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            marks = payload["marks"]
            turns = {str(t["turn"]) for t in self.agent.memory.items}
            if payload["version"] != 1 or not isinstance(marks, dict):
                raise ValueError
            for number, mark in marks.items():
                if number not in turns or not isinstance(mark, dict) or set(mark) != {"answer", "question"}:
                    raise ValueError
                if mark["answer"] not in ANSWERS or mark["question"] not in QUESTIONS:
                    raise ValueError
            self.marks = marks
        except (ValueError, OSError, TypeError, KeyError):
            self.mark_error = "这段对话的判读文件无法读取，已保留原文件。仍可正常试聊。"

    def _rate(self, body):
        if self.mark_error:
            raise RequestError(409, self.mark_error)
        if body.get("session") != self.current:
            raise RequestError(409, "当前对话已切换，请重新选择一条回复。")
        number = body.get("turn")
        if type(number) is not int or not any(t["turn"] == number for t in self.data["messages"]):
            raise RequestError(400, "没有找到需要判读的轮次。")
        key = str(number)
        if "previous" not in body or body["previous"] != self.marks.get(key):
            raise RequestError(409, "这一轮的判读刚被修改，请刷新后核对。")
        updated = self.marks.copy()
        if body.get("clear") is True:
            updated.pop(key, None)
        elif body.get("answer") in ANSWERS and body.get("question") in QUESTIONS:
            updated[key] = {"question": body["question"], "answer": body["answer"]}
        else:
            raise RequestError(400, "请为这一轮选择一个问题和一个答案。")
        try:
            write_json(self.root / self.current / "ratings.json", {"version": 1, "marks": updated})
        except OSError as exc:
            raise RequestError(500, "判读没能保存，原有记录未更改。") from exc
        self.marks = updated

    def _refresh(self):
        ids = self._ids()
        if self.current not in ids:
            ids.insert(0, self.current)
        sessions = []
        current_headers = {}
        for sid in ids:
            path = self.root / sid / "memory.json"
            try:
                st = path.stat()
                identity = (sid, st.st_mtime_ns, st.st_size)
            except OSError:
                identity = None
            if sid == self.current:
                rows = self.agent.memory.items
            elif identity is not None and identity in self._headers:
                # 未修改的其他会话只保留标题和轮数，避免每轮都重新解析全部历史。
                header = self._headers[identity]
                current_headers[identity] = header
                sessions.append(header)
                continue
            else:
                try:
                    rows = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
            if not isinstance(rows, list) or (
                rows and (not isinstance(rows[0], dict) or not isinstance(rows[0].get("user"), str))
            ):
                continue
            title = " ".join(rows[0]["user"].split())[:28] if rows else "新对话"
            header = {"id": sid, "title": title, "count": len(rows)}
            sessions.append(header)
            if identity is not None:
                current_headers[identity] = header
        self._headers = current_headers
        fields = (
            "turn",
            "user",
            "reply",
            "state",
            "interaction",
            "mode",
            "margin",
            "raw_hostility",
            "evidence_turns",
            "manual",
            "recall_engine",
            "recipient",
            "retried",
            "skipped_selection",
            "repeated",
            "operation",
            "route",
        )
        messages = [{k: m[k] for k in fields if k in m} for m in self.agent.memory.items]
        self.data = {
            "sessions": sessions,
            "messages": messages,
            "turn": self.agent.turn,
            "state": self.agent.state.as_dict(),
        }

    def snapshot(self):
        with self.lock:
            return {
                **self.data,
                "session": self.current,
                "phase": self.phase,
                "pending": self.pending,
                "error": self.error,
                "retry": self.retry,
                "retry_refs": self.retry_refs,
                "pending_refs": self.pending_refs,
                "limits": {"count": MAX_REFERENCES, "chars": MAX_REFERENCE_TEXT},
                "marks": self.marks,
                "mark_error": self.mark_error,
            }

    def _generate(self, text, references):
        committed = False
        try:
            if references:
                self.agent.respond(text, references=references)
            else:
                self.agent.respond(text)
            committed = True
            with self.lock:
                self._refresh()
                self.phase = "ready"
                self.pending = ""
                self.pending_refs = []
        except Exception:
            traceback.print_exc()
            with self.lock:
                self.phase = "ready"
                self.pending = ""
                self.pending_refs = []
                if committed:
                    self.retry = ""
                    self.error = "回复已写入存档，但界面刷新失败。请重启试聊，避免重复发送。"
                    self.phase = "failed"
                else:
                    self.retry = text
                    self.retry_refs = references
                    self.error = "本轮未能完成，请查看启动窗口并重试。"

    def command(self, body):
        if not isinstance(body, dict):
            raise RequestError(400, "需要 JSON 对象。")
        op = body.get("op")
        with self.lock:
            if op == "status":
                return self.snapshot()
            if op == "stop" and self.phase in ("ready", "failed"):
                self.phase = "closed"
                return self.snapshot()
            if self.phase != "ready":
                raise RequestError(409, "模型正在处理，请稍后重试。")
            if op == "new":
                if self.agent.turn:
                    self._activate()
            elif op == "switch":
                sid = body.get("target")
                if not isinstance(sid, str) or sid not in self._ids():
                    raise RequestError(404, "没有找到这段对话。")
                self._activate(sid)
            elif op == "rate":
                self._rate(body)
            elif op == "send":
                text = body.get("text")
                if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                    raise RequestError(400, "请输入 1 至 4000 个字符。")
                text.encode("utf-8")
                if body.get("session") != self.current or body.get("turn") != self.agent.turn:
                    raise RequestError(409, "对话已变化，已保留草稿。请核对后再发。")
                references = []
                if "references" in body:
                    try:
                        citations = selected_turns(self.agent.memory.items, body["references"])
                    except ValueError as error:
                        raise RequestError(400, str(error)) from error
                    references = [x["turn"] for x in citations]
                self.phase, self.pending, self.error, self.retry = "generating", text.strip(), "", ""
                self.pending_refs = references
                self.retry_refs = []
                self.job = self.executor.submit(self._generate, self.pending, references)
            else:
                raise RequestError(400, "未知操作。")
            return self.snapshot()

    def close(self):
        self.executor.shutdown(wait=True)


def bind(studio, port=0):
    token = secrets.token_urlsafe(32)
    page = HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # 不把对话或访问口令记到控制台。
            pass

        def _send(self, status, payload, mime="application/json"):
            raw = (
                payload
                if isinstance(payload, bytes)
                else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            )
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; "
                "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
                "base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != address:
                return self._send(404, {})
            self._send(200, page, "text/html")

        def do_POST(self):
            if (
                self.path != "/api"
                or self.headers.get("Host") != address
                or self.headers.get("Origin") != origin
                or not secrets.compare_digest(
                    self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode()
                )
            ):
                return self._send(403, {"error": "请从本机启动窗口重新打开链接。"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 65536 or self.headers.get_content_type() != "application/json":
                    raise RequestError(400, "无效的消息格式或长度。")
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                result = studio.command(body)
            except (ValueError, UnicodeError):
                return self._send(400, {"error": "无法读取本次请求。"})
            except RequestError as e:
                return self._send(e.status, {"error": str(e)})
            try:
                self._send(200, result)
            finally:
                if result["phase"] == "closed":
                    threading.Thread(target=self.server.shutdown, daemon=True).start()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = "127.0.0.1:" + str(server.server_port)
    origin = "http://" + address
    return server, origin + "/#" + token


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-open", action="store_true", help="只输出地址，不自动打开浏览器")
    ap.add_argument(
        "--directory", type=Path, default=ROOT / "saves" / "studio-v2", help="本机试聊专用的存档根目录"
    )
    args = ap.parse_args()
    studio = Studio(args.directory)
    try:
        server, url = bind(studio)
        with server:
            print("试聊页已在本机启动。仅在本机打开下面的地址，请勿转发。", flush=True)
            print(url, flush=True)
            if not args.no_open and os.environ.get("DAWN_NO_OPEN") != "1":
                webbrowser.open(url)
            print("请保留此窗口。用页面里的结束服务按钮或在这里按 Ctrl+C 退出。", flush=True)
            try:
                server.serve_forever(poll_interval=0.25)
            except KeyboardInterrupt:
                pass
    finally:
        studio.close()


if __name__ == "__main__":
    main()
