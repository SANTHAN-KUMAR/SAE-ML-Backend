import streamlit as st
import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import onnxruntime as ort
from pdf2image import convert_from_path
import tempfile


class AnswerSheetExtractor:
    def __init__(self, primary_yolo_path, fallback_yolo_path, register_onnx_path, subject_onnx_path):
        self.primary_yolo = YOLO(primary_yolo_path)
        self._fallback_yolo_path = fallback_yolo_path
        self._fallback_yolo = None

        self.register_session = ort.InferenceSession(register_onnx_path)
        self.subject_session = ort.InferenceSession(subject_onnx_path)

        self.char_map = {i: str(i - 1) for i in range(1, 11)}
        self.char_map.update({i: chr(i - 11 + ord('A')) for i in range(11, 37)})
        self.char_map[0] = ''

    @property
    def fallback_yolo(self):
        if self._fallback_yolo is None:
            self._fallback_yolo = YOLO(self._fallback_yolo_path)
        return self._fallback_yolo

    @staticmethod
    def _preprocess(image_gray, target_w, target_h):
        img = image_gray.resize((target_w, target_h), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return arr[np.newaxis, np.newaxis, :, :]

    @staticmethod
    def _ctc_decode(seq):
        mask = (seq != 0) & (np.diff(seq, prepend=-1) != 0)
        return seq[mask]

    def _run_yolo(self, model, image, label_filter=None):
        results = model(image, conf=0.5, verbose=False, max_det=10)
        boxes = results[0].boxes
        names = results[0].names
        detections = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            label = names[int(box.cls[0])]
            if label_filter and label != label_filter:
                continue
            crop = image[y1:y2, x1:x2]
            detections.append((label, crop, conf, y1))
        return detections

    def detect_regions(self, image):
        detections = self._run_yolo(self.primary_yolo, image)
        register_crops = [(d[1], d[2]) for d in detections if d[0] == "RegisterNumber"]
        subject_crops = [(d[1], d[2], d[3]) for d in detections if d[0] == "SubjectCode"]

        if not subject_crops:
            st.warning("Primary model missed Subject Code. Trying fallback...")
            fallback_dets = self._run_yolo(self.fallback_yolo, image, label_filter="SubjectCode")
            subject_crops = [(d[1], d[2], d[3]) for d in fallback_dets]
            if not subject_crops:
                st.warning("Fallback also missed Subject Code.")

        subject_crops.sort(key=lambda x: x[2])  # sort by y-position (top to bottom)

        return register_crops, [(c[0], c[1]) for c in subject_crops]

    def extract_register_number(self, crop_bgr):
        gray = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY))
        input_arr = self._preprocess(gray, 256, 32)
        output = self.register_session.run(None, {"input": input_arr})[0]
        seq = output.squeeze(1).argmax(axis=1)
        decoded = self._ctc_decode(seq)
        return ''.join(str(d - 1) for d in decoded)

    def extract_subject_code(self, crop_bgr):
        gray = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY))
        input_arr = self._preprocess(gray, 128, 32)
        output = self.subject_session.run(None, {"input": input_arr})[0]
        seq = output.squeeze(1).argmax(axis=1)
        decoded = self._ctc_decode(seq)
        return ''.join(self.char_map.get(int(d), '') for d in decoded)

    def process_answer_sheet(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        register_crops, subject_crops = self.detect_regions(image)
        results = []
        reg_crop = None
        sub_crop = None

        if register_crops:
            best = max(register_crops, key=lambda x: x[1])
            reg_crop = best[0]
            results.append(("Register Number", self.extract_register_number(reg_crop)))
        else:
            st.warning("No Register Number detected.")

        if subject_crops:
            pick = subject_crops[1] if len(subject_crops) >= 2 else subject_crops[0]
            sub_crop = pick[0]
            results.append(("Subject Code", self.extract_subject_code(sub_crop)))
        else:
            st.warning("No Subject Code detected.")

        return results, reg_crop, sub_crop


def main():
    st.title("Answer Sheet Extractor")

    @st.cache_resource
    def load_extractor():
        with st.spinner("Loading models..."):
            ext = AnswerSheetExtractor(
                primary_yolo_path="improved_weights.pt",
                fallback_yolo_path="weights.pt",
                register_onnx_path="register_crnn.onnx",
                subject_onnx_path="subject_crnn.onnx",
            )
            st.success("Models loaded.")
            return ext

    extractor = load_extractor()
    if extractor is None:
        st.stop()

    input_source = st.radio("Select Input Source", ("Upload File", "Webcam"))
    dpi = st.sidebar.slider("PDF DPI", 150, 300, 300, step=50)

    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    image_path = None

    if input_source == "Upload File":
        uploaded = st.file_uploader("Upload Answer Sheet", type=["pdf", "png", "jpg", "jpeg"])
        if uploaded:
            temp_path = os.path.join(temp_dir, uploaded.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded.getbuffer())

            ext = uploaded.name.rsplit(".", 1)[-1].lower()
            if ext == "pdf":
                pages = convert_from_path(temp_path, dpi=dpi, first_page=1, last_page=1)
                if pages:
                    img_name = uploaded.name.rsplit(".", 1)[0] + "_page1.jpg"
                    image_path = os.path.join(temp_dir, img_name)
                    pages[0].save(image_path, "JPEG")
                os.remove(temp_path)
            elif ext in ("png", "jpg", "jpeg"):
                image_path = temp_path

    elif input_source == "Webcam":
        camera_img = st.camera_input("Take a picture")
        if camera_img:
            with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".jpg", delete=False) as tmp:
                tmp.write(camera_img.getvalue())
                image_path = tmp.name

    if image_path and os.path.exists(image_path):
        st.image(image_path, caption="Image to Process", use_column_width=True)

        if st.button("Extract Information"):
            with st.spinner("Processing..."):
                try:
                    results, reg_crop, sub_crop = extractor.process_answer_sheet(image_path)
                    st.success("Done.")

                    if results:
                        st.subheader("Extracted Information:")
                        for label, value in results:
                            st.write(f"**{label}:** {value}")

                    st.subheader("Detected Regions:")
                    if reg_crop is not None:
                        st.image(cv2.cvtColor(reg_crop, cv2.COLOR_BGR2RGB),
                                 caption="Register Number", width=250)
                    if sub_crop is not None:
                        st.image(cv2.cvtColor(sub_crop, cv2.COLOR_BGR2RGB),
                                 caption="Subject Code", width=250)
                except Exception as e:
                    st.error(f"Failed: {e}")
                    st.exception(e)
                finally:
                    if os.path.exists(image_path):
                        os.remove(image_path)


if __name__ == "__main__":
    main()
