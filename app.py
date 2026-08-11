import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from api.main import app

# Visual landing page for Hugging Face Space UI
with gr.Blocks(title="SAMBUT AI API Backend") as demo:
    gr.Markdown(
        """
        # 🤟 SAMBUT AI API Backend
        **Sistem Pengenalan Bahasa Isyarat BISINDO & Speech Intent Parser untuk Pelayanan Puskesmas**
        
         API Backend FastAPI ini siap digunakan oleh tim Full-Stack (Next.js).
        
        ### 🔗 Quick Links:
        - 📄 **Interactive Swagger UI Docs**: [/docs](/docs)
        - 💚 **Health Check Endpoint**: [/health](/health)
        - 🤟 **Sign Prediction API**: `POST /api/v1/sign/predict`
        - 🗣️ **Speech Intent API**: `POST /api/v1/speech/parse`
        """
    )

# Mount FastAPI app onto Gradio root
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
