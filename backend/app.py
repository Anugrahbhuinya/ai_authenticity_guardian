from flask import Flask, request, jsonify
from inference.image_infer import predict_image
from inference.video_infer import predict_video

app = Flask(__name__)

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "AI Authenticity Guardian backend running"})

@app.route("/predict/image", methods=["POST"])
def predict_image_route():
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400

        file = request.files["file"]
        explain = request.form.get("explain", "false") == "true"

        image_bytes = file.read()
        result = predict_image(image_bytes, explain=explain)

        return jsonify(result)

    except Exception as e:
        print("❌ Backend error:", e)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/predict/video", methods=["POST"])
def predict_video_route():
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No video uploaded"}), 400

        video_bytes = request.files["file"].read()
        result = predict_video(video_bytes)
        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500





if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
