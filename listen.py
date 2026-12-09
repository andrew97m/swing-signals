"""Answers Take/Skip taps straight away. Runs for up to ~5.5 hours per GitHub job, long-polling Telegram,
and saves taps and replies to taps.json (signal_bot.py copies them into labels.json)."""
import os, json, time, subprocess
from datetime import datetime, timezone
import signal_bot as B

HERE = os.path.dirname(os.path.abspath(__file__))
TAPS = os.path.join(HERE, "taps.json")
RUN_FOR = float(os.environ.get("LISTEN_SECONDS", 5.5 * 3600))


def load():
    try:
        with open(TAPS) as f: return json.load(f)
    except Exception:
        return {"offset": B.load_labels().get("offset", 0), "taps": {}, "notes": []}


def save_and_push(T, why):
    with open(TAPS, "w") as f: json.dump(T, f, indent=1, sort_keys=True)
    if os.environ.get("GITHUB_ACTIONS"):
        sh = lambda c: subprocess.run(c, shell=True, cwd=HERE, capture_output=True, text=True)
        sh("git add taps.json"); sh(f'git commit -m "{why}"')
        for _ in range(3):
            sh("git pull --rebase -q")
            if sh("git push -q").returncode == 0: return
            time.sleep(3)
        print("push failed")


def main():
    T = load(); t_end = time.time() + RUN_FOR
    wh = B.tg("getWebhookInfo", data={}) or {}
    if wh.get("url"): B.tg("deleteWebhook", data={})
    print("listening for taps, offset", T["offset"])
    while time.time() < t_end:
        ups = B.tg("getUpdates", data=dict(offset=T["offset"], timeout=50,
                                           allowed_updates=json.dumps(["callback_query", "message"])))
        if ups is None: time.sleep(10); continue
        changed = []
        for u in ups:
            T["offset"] = u["update_id"] + 1
            cq = u.get("callback_query")
            if cq and ":" in cq.get("data", ""):
                kind, aid = cq["data"].split(":", 1)
                choice = "take" if kind == "T" else "skip"
                B.tg("answerCallbackQuery", data=dict(callback_query_id=cq["id"],
                                                      text="Taken ✓" if choice == "take" else "Skipped"))
                m = cq.get("message") or {}
                if m: B.tg("editMessageReplyMarkup", data=dict(chat_id=m["chat"]["id"], message_id=m["message_id"],
                                                               reply_markup=B.buttons(aid, choice)))
                T["taps"][aid] = dict(take=choice, at=datetime.now(timezone.utc).isoformat())
                changed.append(f"{choice} {aid}")
                continue
            msg = u.get("message")
            if msg and msg.get("text") and not msg["text"].startswith("/"):
                T["notes"].append(dict(text=msg["text"], reply_to=(msg.get("reply_to_message") or {}).get("message_id"),
                                       at=datetime.fromtimestamp(msg["date"], timezone.utc).isoformat()))
                changed.append("note")
        if ups:
            if changed: print("saved:", ", ".join(changed))
            save_and_push(T, "save Take/Skip taps")
    print("listener finished")


if __name__ == "__main__":
    main()
