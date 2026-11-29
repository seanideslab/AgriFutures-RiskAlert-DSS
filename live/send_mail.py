#!/usr/bin/env python3
"""用 Gmail 寄通知信（給 GitHub Actions 用）。
用法：python send_mail.py <標題> <內文檔> [附件 HTML]
需要的 GitHub Secrets：GMAIL_USER（寄件 Gmail）、GMAIL_APP_PASSWORD（應用程式密碼）、MAIL_TO（收件人，可多個用逗號分隔）
"""
import os
import re
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path


def main():
    user, pw = os.environ.get("GMAIL_USER"), os.environ.get("GMAIL_APP_PASSWORD")
    to = os.environ.get("MAIL_TO") or user
    if not (user and pw):
        print("沒有設定 GMAIL_USER / GMAIL_APP_PASSWORD，略過寄信")
        return
    title, body = sys.argv[1], Path(sys.argv[2]).read_text(encoding="utf-8")
    plain = re.sub(r"\*\*(.*?)\*\*", r"\1", body)
    plain = re.sub(r"(?m)^_(.*)_$", r"\1", plain)
    plain = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1：\2", plain)
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = title, user, to
    msg.set_content(plain)
    if len(sys.argv) > 3 and Path(sys.argv[3]).exists():
        p = Path(sys.argv[3])
        msg.add_attachment(p.read_bytes(), maintype="text", subtype="html", filename=p.name)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as s:
        s.login(user, pw.replace(" ", ""))
        s.send_message(msg)
    print(f"已寄出給 {to}")


if __name__ == "__main__":
    main()
