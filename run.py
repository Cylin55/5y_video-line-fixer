"""啟動台詞修正工具（只在本機 127.0.0.1 提供服務）並打開瀏覽器。"""
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn

PORT = 8770
URL = f'http://127.0.0.1:{PORT}/'


def main():
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(('127.0.0.1', PORT)) == 0:
            webbrowser.open(URL)
            print('工具已經在執行，已直接打開網頁。')
            return

    def open_when_ready():
        for _ in range(120):
            try:
                with urllib.request.urlopen(URL + 'api/health', timeout=2):
                    pass
                webbrowser.open(URL)
                return
            except OSError:
                time.sleep(1)

    if '--no-browser' not in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run('app.server:app', host='127.0.0.1', port=PORT, workers=1)


if __name__ == '__main__':
    main()
