"""
Arabic Multimodal Emotion Detection — Final System
====================================================
End-to-end pipeline that takes a video (URL or local file), and produces:
  1. Emotion_Results.xlsx    — per-segment dialogue, timing, emotion, confidence
  2. emotions.srt            — subtitle file (plays in any video player)
  3. video_with_emotions.mp4 — the original video with an emotion overlay

Pipeline: download/load video -> extract audio -> transcribe with Whisper
(Arabic) -> silence-aware segmentation -> per-segment text-emotion +
facial-emotion (DeepFace, 5 sampled frames) -> weighted fusion -> harmful-
content keyword screening + hate-speech classifier -> Excel / SRT / video
overlay outputs.

Usage:
    python 4_emotion_analysis_system.py --url "https://youtube.com/watch?v=..."
    python 4_emotion_analysis_system.py --video path/to/local_video.mp4
"""

import argparse
import os
import warnings

import cv2
import librosa
import numpy as np
import pandas as pd
import whisper
from deepface import DeepFace
from moviepy.editor import CompositeVideoClip, TextClip, VideoFileClip
from transformers import pipeline
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ================================================================
# SETTINGS
# ================================================================
# Custom fine-tuned text-emotion model (see src/2_train_model.py), published
# on the author's own Hugging Face account.
TEXT_MODEL = "engdarwish/Arabic_Multimodal_Emotion_Detection"
TEXT_MODEL_SUBFOLDER = "Training_Results/model"
TEXT_MODEL_FALLBACK = "alpcansoydas/bert-base-arabic-emotion-analysis-v2"
HATE_SPEECH_MODEL = "Hate-speech-CNERG/dehatebert-mono-arabic"

TEXT_WEIGHT = 0.6
VISUAL_WEIGHT = 0.4

EMOTION_EMOJI = {
    "joy": "\U0001F60A Joy", "sadness": "\U0001F622 Sadness", "anger": "\U0001F620 Anger",
    "fear": "\U0001F628 Fear", "anxiety": "\U0001F630 Anxiety", "disgust": "\U0001F922 Disgust",
    "surprise": "\U0001F632 Surprise", "neutral": "\U0001F610 Neutral",
    "pride": "\U0001F624 Pride", "love": "❤️ Love",
}

LABEL_MAP = {
    "happy": "joy", "sad": "sadness", "angry": "anger", "fear": "fear",
    "disgust": "disgust", "surprise": "anxiety", "neutral": "neutral",
}

# Keyword lists used as a lightweight, transparent complement to the
# hate-speech classifier — not a replacement for it.
HARMFUL_KEYWORDS = {
    "bullying": ["غبي", "حمار", "تافه", "ما تفهم", "أحمق", "ما تستاهل"],
    "discriminatory": ["بس لأنهم من", "هذول", "أمثالهم", "ما ينفعون"],
    "explicit_hate": ["أكرهكم", "ما تستحقون", "أبغضكم", "لا تستحقون العيش"],
    "implicit_hate": ["معروف عنهم", "دايماً المشاكل", "هذا طبعهم"],
    "incitement": ["لازم نخلص منهم", "حشرات", "نتخلص"],
    "aggression": ["انتبه لكلامك", "أعلمك الأدب", "سد حلقك", "اسكت"],
}


# ================================================================
# VIDEO INPUT
# ================================================================
def download_video(url: str, out_path: str = "input_video.mp4") -> str:
    if os.path.exists(out_path):
        os.remove(out_path)
    import yt_dlp
    ydl_opts = {"format": "best[ext=mp4]/best", "outtmpl": out_path,
                "quiet": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path


# ================================================================
# TRANSCRIPTION + SEGMENTATION
# ================================================================
def transcribe_audio(video_path: str, audio_path: str = "audio.wav"):
    print("Extracting audio...")
    video_clip = VideoFileClip(video_path)
    video_clip.audio.write_audiofile(audio_path, verbose=False, logger=None)

    print("Transcribing with Whisper (Arabic)...")
    whisper_model = whisper.load_model("medium")
    result = whisper_model.transcribe(audio_path, language="ar", task="transcribe")
    print(f"Transcription done — {len(result['segments'])} segments")
    return audio_path, result["segments"]


def get_silence_boundaries(audio_path, top_db=35, min_silence_sec=0.4):
    y, sr = librosa.load(audio_path, sr=None)
    intervals = librosa.effects.split(y, top_db=top_db)
    times = np.array([i / sr for i in intervals.flatten()])
    boundaries = []
    in_silence = False
    sil_start = 0
    for i in range(0, len(times) - 1, 2):
        if i + 1 < len(times):
            gap = times[i + 1] - times[i] if i > 0 else 0
            if gap > min_silence_sec and not in_silence:
                in_silence, sil_start = True, times[i]
            elif in_silence:
                boundaries.append((sil_start + times[i]) / 2)
                in_silence = False
    return boundaries


def smart_segment(raw_segs, silence_bounds):
    segments = []
    for seg in raw_segs:
        cut = False
        for sb in silence_bounds:
            if seg["start"] < sb < seg["end"]:
                segments.append({"start": seg["start"], "end": sb, "text": seg["text"]})
                segments.append({"start": sb, "end": seg["end"], "text": seg["text"]})
                cut = True
                break
        if not cut:
            segments.append(seg)
    return segments


def segment_audio(audio_path, raw_segments):
    print("Smart segmentation...")
    try:
        silence_bounds = get_silence_boundaries(audio_path)
        segments = smart_segment(raw_segments, silence_bounds)
        print(f"{len(segments)} segments (silence-aware)")
    except Exception:
        segments = raw_segments
        print(f"{len(segments)} segments (raw Whisper)")
    return segments


# ================================================================
# MODEL LOADING
# ================================================================
def load_models():
    print("Loading emotion models...")
    try:
        text_pipe = pipeline("text-classification", model=TEXT_MODEL,
                              subfolder=TEXT_MODEL_SUBFOLDER, top_k=None)
        print(f"Custom trained model loaded: {TEXT_MODEL}")
    except Exception as e:
        print(f"Custom model failed ({e}), falling back to default...")
        text_pipe = pipeline("text-classification", model=TEXT_MODEL_FALLBACK, top_k=None)
        print("Default model loaded")

    try:
        hate_pipe = pipeline("text-classification", model=HATE_SPEECH_MODEL, top_k=None)
        hate_model_loaded = True
        print("Hate speech model loaded")
    except Exception:
        hate_pipe, hate_model_loaded = None, False
        print("Hate speech model not available — using keyword fallback")

    return text_pipe, hate_pipe, hate_model_loaded


# ================================================================
# PER-SEGMENT PROCESSING
# ================================================================
def analyze_text(text_pipe, text):
    try:
        scores = text_pipe(text[:512])[0]
        probs = {LABEL_MAP.get(item["label"].lower(), item["label"]): item["score"] for item in scores}
        return probs, max(probs, key=probs.get)
    except Exception:
        return {"neutral": 1.0}, "neutral"


def check_hate_speech(hate_pipe, hate_model_loaded, text):
    if hate_model_loaded:
        try:
            scores = hate_pipe(text[:512])[0]
            hate_dict = {item["label"]: item["score"] for item in scores}
            hate_label = max(hate_dict, key=hate_dict.get)
            return 1 if hate_label in ("LABEL_1", "HATE", "hate") else 0
        except Exception:
            return 0
    bad_words = ["غبي", "حمار", "تافه", "اكرهك"]
    return 1 if any(w in text for w in bad_words) else 0


def analyze_visual(cap, start, end):
    sample_times = [start + 0.1, start + (end - start) * 0.25,
                    start + (end - start) * 0.5, start + (end - start) * 0.75, end - 0.1]
    vis_scores, valid_frames = {}, 0
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        try:
            analysis = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False, silent=True)
            for emo, sc in analysis[0]["emotion"].items():
                emo = LABEL_MAP.get(emo.lower(), emo)
                vis_scores[emo] = vis_scores.get(emo, 0) + sc / 100
            valid_frames += 1
        except Exception:
            pass
    if vis_scores and valid_frames > 0:
        visual_emotion = max(vis_scores, key=vis_scores.get)
        return visual_emotion, vis_scores[visual_emotion] / valid_frames
    return None, 0


def process_segments(video_path, segments, text_pipe, hate_pipe, hate_model_loaded):
    cap = cv2.VideoCapture(video_path)
    results = []
    print("Processing segments...")

    for seg in tqdm(segments):
        start, end, text = seg["start"], seg["end"], seg["text"].strip()
        if text == "" or (end - start) < 0.5:
            continue

        text_probs, text_emotion = analyze_text(text_pipe, text)
        is_hate = check_hate_speech(hate_pipe, hate_model_loaded, text)
        visual_emotion, visual_score = analyze_visual(cap, start, end)

        combined = {}
        for emo, sc in text_probs.items():
            combined[emo] = combined.get(emo, 0) + sc * TEXT_WEIGHT
        if visual_emotion:
            combined[visual_emotion] = combined.get(visual_emotion, 0) + visual_score * VISUAL_WEIGHT

        final_emotion = max(combined, key=combined.get) if combined else "neutral"
        confidence = round(combined.get(final_emotion, 0), 3)

        sarcasm = 1 if (text_emotion == "joy" and visual_emotion in ("anger", "sadness", "disgust")) else 0
        bullying = 1 if any(w in text for w in HARMFUL_KEYWORDS["bullying"]) else 0
        discriminatory = 1 if any(w in text for w in HARMFUL_KEYWORDS["discriminatory"]) else 0
        explicit_hate = 1 if (is_hate == 1 or any(w in text for w in HARMFUL_KEYWORDS["explicit_hate"])) else 0
        aggression = 1 if any(w in text for w in HARMFUL_KEYWORDS["aggression"]) else 0

        results.append({
            "Start_Time": round(start, 2), "End_Time": round(end, 2),
            "Duration_sec": round(end - start, 2), "Text": text,
            "Final_Emotion": final_emotion, "Confidence_%": f"{round(confidence * 100, 1)}%",
            "Confidence_raw": confidence, "Text_Emotion": text_emotion,
            "Visual_Emotion": visual_emotion or "N/A", "Sarcasm": sarcasm,
            "Bullying": bullying, "Discriminatory": discriminatory,
            "Explicit_Hate": explicit_hate, "Aggression": aggression,
        })

    cap.release()
    df = pd.DataFrame(results)
    print(f"Processed {len(df)} segments")
    return df


# ================================================================
# OUTPUT GENERATION
# ================================================================
def seconds_to_timestamp(s):
    h, m, sec = int(s // 3600), int((s % 3600) // 60), s % 60
    return f"{h:02d}:{m:02d}:{sec:05.2f}"


def seconds_to_srt_time(s):
    h, m, sec, ms = int(s // 3600), int((s % 3600) // 60), int(s % 60), int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def write_excel(df, path="Emotion_Results.xlsx"):
    from openpyxl.styles import Alignment, PatternFill

    df["Start_Timestamp"] = df["Start_Time"].apply(seconds_to_timestamp)
    df["End_Timestamp"] = df["End_Time"].apply(seconds_to_timestamp)
    cols = ["Start_Timestamp", "End_Timestamp", "Start_Time", "End_Time", "Duration_sec",
            "Text", "Final_Emotion", "Confidence_%", "Text_Emotion", "Visual_Emotion",
            "Sarcasm", "Bullying", "Discriminatory", "Explicit_Hate", "Aggression"]
    df_excel = df[cols].copy()

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df_excel.to_excel(writer, index=False, sheet_name="Emotions")
        ws = writer.sheets["Emotions"]
        ws.column_dimensions["F"].width = 50
        ws.column_dimensions["G"].width = 15
        ws.column_dimensions["H"].width = 12

        emotion_colors = {"joy": "FFD700", "sadness": "6495ED", "anger": "FF4444",
                          "fear": "9370DB", "anxiety": "FFA500", "disgust": "90EE90",
                          "neutral": "D3D3D3", "surprise": "FF69B4", "pride": "DAA520"}
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            emotion_val = row[6].value
            if emotion_val and emotion_val.lower() in emotion_colors:
                row[6].fill = PatternFill("solid", fgColor=emotion_colors[emotion_val.lower()])
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="center")
    print(f"Excel saved: {path}")


def write_srt(df, path="emotions.srt"):
    with open(path, "w", encoding="utf-8") as f:
        for i, row in df.iterrows():
            emotion_label = EMOTION_EMOJI.get(row["Final_Emotion"], row["Final_Emotion"])
            f.write(f"{i + 1}\n")
            f.write(f"{seconds_to_srt_time(row['Start_Time'])} --> {seconds_to_srt_time(row['End_Time'])}\n")
            f.write(f"{row['Text']}\n")
            f.write(f"[{emotion_label}  {row['Confidence_%']}]\n\n")
    print(f"SRT saved: {path}")


def write_video_overlay(video_path, df, out_path="video_with_emotions.mp4"):
    print("Generating video with emotion overlay...")
    try:
        base_video = VideoFileClip(video_path)
        clips = [base_video]
        for _, row in df.iterrows():
            start, end = row["Start_Time"], row["End_Time"]
            label = EMOTION_EMOJI.get(row["Final_Emotion"], row["Final_Emotion"])
            arabic = row["Text"][:40] + ("..." if len(row["Text"]) > 40 else "")

            try:
                txt_clip = (TextClip(f"{label}  {row['Confidence_%']}", fontsize=36, color="white",
                                      bg_color="rgba(0,0,0,0.6)", font="Arial", method="caption",
                                      size=(base_video.w, None))
                            .set_position(("center", base_video.h - 90)).set_start(start).set_end(end))
                clips.append(txt_clip)
            except Exception:
                pass
            try:
                arabic_clip = (TextClip(arabic, fontsize=28, color="yellow", bg_color="rgba(0,0,0,0.5)",
                                         font="Arial", method="caption", size=(base_video.w, None))
                               .set_position(("center", base_video.h - 140)).set_start(start).set_end(end))
                clips.append(arabic_clip)
            except Exception:
                pass

        CompositeVideoClip(clips).write_videofile(out_path, codec="libx264", audio_codec="aac",
                                                    verbose=False, logger=None)
        print(f"Video saved: {out_path}")
        return True
    except Exception as e:
        print(f"Video overlay failed: {e} — Excel and SRT are still available.")
        return False


# ================================================================
# MAIN
# ================================================================
def run(video_path: str):
    audio_path, raw_segments = transcribe_audio(video_path)
    text_pipe, hate_pipe, hate_model_loaded = load_models()
    segments = segment_audio(audio_path, raw_segments)
    df = process_segments(video_path, segments, text_pipe, hate_pipe, hate_model_loaded)

    write_excel(df)
    write_srt(df)
    write_video_overlay(video_path, df)

    print("\nEmotion summary:")
    print(df["Final_Emotion"].value_counts().to_string())
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="Video URL (YouTube etc.) to download and analyze")
    parser.add_argument("--video", help="Path to a local video file to analyze")
    args = parser.parse_args()

    if args.url:
        path = download_video(args.url)
    elif args.video:
        path = args.video
    else:
        parser.error("Provide either --url or --video")

    run(path)
