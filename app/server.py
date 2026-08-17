import os
import sys
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

# Resolve and inject root directory into path to import src modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.transformer.predict import predict_citation_intent

PORT = 8080
HTML_DIR = os.path.dirname(os.path.abspath(__file__))

class CitationClassifierHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Route to serve the index.html frontend
        if self.path == "/" or self.path == "/index.html":
            file_path = os.path.join(HTML_DIR, "index.html")
            if os.path.exists(file_path):
                self.send_response(200)
                self.send_header("Content-type", "text/html; charset=utf-8")
                self.end_headers()
                with open(file_path, "r", encoding="utf-8") as f:
                    self.wfile.write(f.read().encode("utf-8"))
            else:
                self.send_error(404, "index.html File Not Found")
        else:
            self.send_error(404, "File Not Found")

    def do_POST(self):
        # Route to serve predictions
        if self.path == "/predict":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                text = data.get("text", "")
                
                if not text:
                    self.send_response(400)
                    self.send_header("Content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Text field is empty"}).encode('utf-8'))
                    return
                
                # Predict
                result = predict_citation_intent(text)
                
                self.send_response(200)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode('utf-8'))
                
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self.send_error(404, "API Endpoint Not Found")

def run_server():
    server_address = ('', PORT)
    httpd = HTTPServer(server_address, CitationClassifierHandler)
    print(f"==================================================")
    print(f"🎓 Citation Intent Web Portal running on Port {PORT}")
    print(f"🔗 Open http://localhost:{PORT} in your browser")
    print(f"==================================================")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == "__main__":
    run_server()
