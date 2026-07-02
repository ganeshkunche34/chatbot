import http.server
import socketserver
import json
import urllib.request
import urllib.error
import os
import sys

PORT = 8000
# Ensure static files directory is correct relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')

class ChatHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # Override the directory argument for modern Python (>=3.7) to serve static directory
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def do_GET(self):
        if self.path == '/api/models':
            self.handle_models()
        else:
            # Fallback to SimpleHTTPRequestHandler's default static file serving
            super().do_GET()

    def do_POST(self):
        if self.path == '/api/chat':
            self.handle_chat()
        else:
            self.send_error(404, "Endpoint not found")

    def handle_models(self):
        """Fetch available models from the local Ollama instance."""
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags")
            with urllib.request.urlopen(req, timeout=5) as response:
                raw_data = response.read().decode('utf-8')
                ollama_data = json.loads(raw_data)
                
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(ollama_data).encode('utf-8'))
        except Exception as e:
            # Fallback if Ollama is not active or hasn't loaded yet
            print(f"Error fetching models from Ollama: {e}", file=sys.stderr)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            fallback = {
                "models": [
                    {"name": "tinyllama:latest"},
                    {"name": "llama3:latest"}
                ]
            }
            self.wfile.write(json.dumps(fallback).encode('utf-8'))

    def handle_chat(self):
        """Proxy chat request to Ollama and stream output back via SSE."""
        try:
            # Read POST body
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                self.send_error(400, "Bad Request: Missing body")
                return

            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            prompt = data.get('prompt')
            model = data.get('model', 'tinyllama:latest')
            history = data.get('history', [])
            
            if not prompt:
                self.send_error(400, "Bad Request: Missing 'prompt'")
                return

            # Reconstruct message list for Ollama's chat API
            messages = []
            for msg in history:
                messages.append({
                    "role": msg.get('role'),
                    "content": msg.get('content')
                })
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            ollama_payload = {
                "model": model,
                "messages": messages,
                "stream": True
            }
            
            # Send streaming request to Ollama
            req = urllib.request.Request(
                "http://localhost:11434/api/chat",
                data=json.dumps(ollama_payload).encode('utf-8'),
                headers={"Content-Type": "application/json"}
            )
            
            # Send SSE Headers to client
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            
            # Read from Ollama stream and write SSE chunks to client browser
            with urllib.request.urlopen(req, timeout=30) as response:
                while True:
                    line = response.readline()
                    if not line:
                        break
                    
                    try:
                        chunk = json.loads(line.decode('utf-8'))
                        text = chunk.get('message', {}).get('content', '')
                        done = chunk.get('done', False)
                        
                        # Format as SSE
                        sse_line = f"data: {json.dumps({'response': text})}\n\n"
                        self.wfile.write(sse_line.encode('utf-8'))
                        self.wfile.flush()
                        
                        if done:
                            break
                    except json.JSONDecodeError:
                        continue
                        
        except urllib.error.URLError as url_err:
            print(f"Connection to Ollama failed: {url_err}", file=sys.stderr)
            self.send_response(200) # Send 200 with error chunk so frontend receives it nicely
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            err_data = {"response": "Error: Could not connect to local Ollama instance. Is Ollama running?"}
            self.wfile.write(f"data: {json.dumps(err_data)}\n\n".encode('utf-8'))
        except Exception as e:
            print(f"Internal server error: {e}", file=sys.stderr)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            err_data = {"response": f"Error: Internal backend error. {str(e)}"}
            self.wfile.write(f"data: {json.dumps(err_data)}\n\n".encode('utf-8'))

# Custom socketserver to allow address reuse and avoid port-in-use errors
class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

if __name__ == '__main__':
    # Make sure static directory exists
    if not os.path.exists(STATIC_DIR):
        print(f"Error: Static directory not found at {STATIC_DIR}", file=sys.stderr)
        sys.exit(1)

    print(f"Starting server on http://localhost:{PORT}")
    print(f"Serving files from {STATIC_DIR}")
    
    with ReusableTCPServer(("", PORT), ChatHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
            sys.exit(0)
