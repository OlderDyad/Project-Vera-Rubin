"""
notify_windows.py — Lightweight Windows desktop notification helper.
Uses PowerShell + System.Windows.Forms.NotifyIcon (no external dependencies).

Usage:
    python notify_windows.py --title "Rubin Sweep" --message "2 new candidates found"
"""

import argparse
import subprocess
import sys


def send_windows_notification(title: str, message: str, duration_ms: int = 8000) -> bool:
    """Display a Windows desktop balloon/toast notification."""
    if sys.platform != "win32":
        print(f"[Notification skipped on {sys.platform}] {title}: {message}")
        return False

    safe_title = title.replace("'", "''")
    safe_msg = message.replace("'", "''")

    ps_script = f"""
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$notify = New-Object System.Windows.Forms.NotifyIcon
$notify.Icon = [System.Drawing.SystemIcons]::Information
$notify.BalloonTipIcon = [System.Windows.Forms.ToolTipIcon]::Info
$notify.BalloonTipTitle = '{safe_title}'
$notify.BalloonTipText = '{safe_msg}'
$notify.Visible = $true
$notify.ShowBalloonTip({duration_ms})
Start-Sleep -Milliseconds 1500
$notify.Dispose()
"""
    result = subprocess.run(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a Windows desktop notification.")
    parser.add_argument("--title", default="Rubin LSST Sweep", help="Notification title")
    parser.add_argument("--message", required=True, help="Notification body text")
    args = parser.parse_args()
    ok = send_windows_notification(args.title, args.message)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
