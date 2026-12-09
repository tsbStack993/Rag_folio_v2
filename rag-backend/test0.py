import httpx
import json

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"

def test_chat():
    print(f"--> Testing Ollama chat endpoint with model: {MODEL_NAME}")
    
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Hello! Reply with 'OK' if you can read this."}],
        "stream": False
    }
    
    try:
        response = httpx.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=30.0)
        
        # If model is missing, Ollama returns a 404
        if response.status_code == 404:
            print(f"\n[ERROR] 404 Not Found: Model '{MODEL_NAME}' is not pulled in Ollama.")
            print("Run this command in your terminal to pull it:")
            print(f"  ollama pull {MODEL_NAME}")
            return
            
        response.raise_for_status()
        result = response.json()
        
        message_content = result.get("message", {}).get("content", "")
        print(f"\n[SUCCESS] Ollama responded successfully!\nResponse: {message_content}")
        
    except httpx.ConnectError:
        print(f"\n[ERROR] Could not connect to Ollama at {OLLAMA_BASE_URL}. Is Ollama running?")
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_chat()