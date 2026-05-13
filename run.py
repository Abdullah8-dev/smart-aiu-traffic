"""
Entry point - run from project root:
    python run.py
Then open http://localhost:5000
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app import app
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Smart City AI System")
    print("  Open http://localhost:5000 in your browser")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
