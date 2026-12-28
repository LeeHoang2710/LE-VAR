"""Serve the cross-attention viewer on localhost only."""
import argparse, functools, http.server, json, os, os.path as osp

HERE = osp.dirname(osp.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html', '/cases.json'):
            if path == '/cases.json':
                body = json.dumps(sorted(d for d in os.listdir(self.directory)
                                         if osp.isfile(osp.join(self.directory, d, 'meta.json')))).encode()
                kind = 'application/json'
            else:
                body, kind = open(osp.join(HERE, 'index.html'), 'rb').read(), 'text/html; charset=utf-8'
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='outputs/xattn')
    p.add_argument('--port', type=int, default=8784)
    a = p.parse_args()
    print(f'http://127.0.0.1:{a.port}', flush=True)
    http.server.ThreadingHTTPServer(
        ('127.0.0.1', a.port), functools.partial(Handler, directory=osp.abspath(a.dir))).serve_forever()
