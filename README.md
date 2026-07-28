<div align="center">

# 🎭 Arabic Multimodal Emotion & Harmful-Content Detection

### Fusing what's said with what's shown to understand emotion — and flag harm — in Arabic video
### دمج ما يُقال مع ما يظهر لفهم المشاعر — وكشف الضرر — في الفيديو العربي

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Model-engdarwish-FFD21E)](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection)
[![License: MIT](https://img.shields.io/badge/License-MIT-00C896.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-eahmeddarwish-181717?logo=github)](https://github.com/eahmeddarwish/arabic-emotion-detector)

**Built by [Ahmed Darwish](mailto:eahmeddarwish@gmail.com)**

[🤗 Model on Hugging Face](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection) · [📖 Documentation](#-table-of-contents) · [⭐ Star on GitHub](https://github.com/eahmeddarwish/arabic-emotion-detector)

</div>

![Illustrative output preview — Arabic subtitle with fused emotion badge](docs/output_preview.png)

<p align="center"><sub>Mockup rendering of the pipeline's output format (subtitle + emotion badge) — built to show the target UX before/alongside real runs. See <a href="#-quick-start--البدء-السريع">Quick Start</a> to generate one from an actual video.</sub></p>

---

## 🌍 Overview | نظرة عامة

**[English]**
This project watches an Arabic-language video and, for every spoken
segment, works out what emotion is being expressed — by fusing what was
*said* (text, transcribed with Whisper) with what was *shown* (facial
expression, via DeepFace) — and flags bullying, discriminatory, or
hateful language along the way. The output is a color-coded Excel
report, an SRT subtitle file, and an optional video with a live emotion
overlay.

This is a personal, non-commercial, open-source project. The system
design, the data-aggregation and label-resolution logic, model training
and evaluation, and the final multimodal pipeline are all my own work. A
small amount of raw video footage used during dataset collection was
contributed by others; that raw footage is intentionally **not**
included in this repository — only the code is.

**[العربية]**
هذا المشروع يشاهد فيديو باللغة العربية، ولكل مقطع كلام يحدد المشاعر
المعبَّر عنها — من خلال دمج ما قيل (النص، بعد تفريغه صوتيًا باستخدام
Whisper) مع ما ظهر (تعبيرات الوجه، باستخدام DeepFace) — ويكشف عن أي
تنمّر أو تمييز أو خطاب كراهية أثناء ذلك. الناتج هو تقرير إكسل ملوّن حسب
الشعور، وملف ترجمة SRT، وفيديو اختياري بشرح مباشر للمشاعر فوق الصورة.

هذا مشروع شخصي، غير ربحي، ومفتوح المصدر بالكامل. تصميم النظام، ومنطق
تجميع البيانات وحسم التصنيف النهائي، وتدريب النموذج وتقييمه، والنظام
النهائي متعدد الوسائط — كل هذا من عملي الشخصي. جزء صغير من لقطات الفيديو
الخام المستخدمة في جمع البيانات ساهم به آخرون أثناء التصوير فقط؛ هذه
اللقطات الخام لم تُدرَج عمدًا في هذا المستودع — الأكواد فقط هي المنشورة.

---

## 📑 Table of contents

- [Key Features](#-key-features--المميزات)
- [Architecture](#-architecture--المعمارية)
- [Quick Start](#-quick-start--البدء-السريع)
- [Dataset & Labeling](#-dataset--labeling--البيانات-والتوسيم)
- [Model Training & Results](#-model-training--results--تدريب-النموذج-والنتائج)
- [Configuration](#-configuration--الإعدادات)
- [Privacy & Ethics Notes](#-privacy--ethics-notes--ملاحظات-الخصوصية-والأخلاقيات)
- [Honest Limitations](#-honest-limitations--القيود-الصادقة)
- [Roadmap](#-roadmap--خطة-التطوير)
- [Author](#-author--المطور)
- [License](#-license--الترخيص)

---

## ✨ Key Features | المميزات

| Feature / الميزة | Details / التفاصيل |
|---|---|
| 🎙️ **Arabic ASR** | Whisper (`medium`) transcription with silence-aware re-segmentation, not raw ASR chunking |
| 🧠 **Custom 8-class emotion model** | AraBERT fine-tuned on a purpose-built, human-labeled Arabic dataset — [published on Hugging Face](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection) |
| 👁️ **Facial emotion analysis** | DeepFace samples 5 frames per segment for a visual emotion signal |
| ⚖️ **Weighted multimodal fusion** | Text and visual scores combined (60/40) into one final emotion per segment |
| 🚫 **Harmful-content screening** | Dedicated Arabic hate-speech classifier + transparent, auditable keyword layer |
| 📊 **Rigorous evaluation** | Cohen's Kappa inter-rater reliability, held-out test set, class-weighted vs. normal comparison, classic-ML baselines |
| 📁 **Three ready-to-use outputs** | Color-coded Excel report, SRT subtitles, optional burned-in video overlay |
| 🔓 **Fully reproducible pipeline** | Every stage — aggregation, training, evaluation, inference — is a standalone, documented script |

---

## 🏗️ Architecture | المعمارية

![Pipeline architecture](docs/architecture.png)

*[View / edit this diagram live in Lucidchart](https://lucid.app/lucidchart/6f05dea1-7b90-4ea5-9c6e-1dbbeb9c4952/view) · [عرض/تعديل المخطط مباشرة في Lucidchart](https://lucid.app/lucidchart/6f05dea1-7b90-4ea5-9c6e-1dbbeb9c4952/view)*

```
arabic-emotion-detector/
├── src/
│   ├── 1_data_aggregation.py        ← raw annotations -> clean labeled dataset + split
│   ├── 2_train_model.py             ← AraBERT fine-tuning (normal or class-weighted)
│   ├── 3_evaluate_model.py          ← test-set evaluation, confusion matrix, baseline comparison
│   └── 4_emotion_analysis_system.py ← final video -> Excel/SRT/overlay pipeline
├── docs/
│   ├── architecture.png
│   ├── output_preview.png
│   ├── confusion_matrix_normal.png
│   └── confusion_matrix_weighted.png
├── requirements.txt
├── .gitignore
└── LICENSE
```

**[English]** Each stage is a standalone script with a clear contract: `1_data_aggregation.py` turns raw labeled spreadsheets into `train/val/test.csv`; `2_train_model.py` consumes those and produces a model directory; `3_evaluate_model.py` consumes a model directory and produces metrics + confusion matrices; `4_emotion_analysis_system.py` consumes any video and is fully independent of the training scripts (it loads the already-published Hugging Face model). Nothing is a notebook-only, non-reproducible mess — every step can be run, inspected, and re-run from the command line.

**[العربية]** كل مرحلة نص برمجي مستقل بعقدٍ واضح: `1_data_aggregation.py` يحوّل جداول البيانات الموسومة الخام إلى `train/val/test.csv`؛ و`2_train_model.py` يستهلكها وينتج مجلد نموذج؛ و`3_evaluate_model.py` يستهلك مجلد النموذج وينتج المقاييس ومصفوفات الالتباس؛ و`4_emotion_analysis_system.py` يستهلك أي فيديو ومستقل تمامًا عن أكواد التدريب (يحمّل النموذج المنشور بالفعل على Hugging Face). لا شيء هنا حبيس دفتر Colab غير قابل لإعادة التنفيذ — كل خطوة يمكن تشغيلها وفحصها وإعادة تشغيلها من سطر الأوامر.

---

## 🚀 Quick Start | البدء السريع

**[English]**
**Prerequisites**: Python 3.10+, `ffmpeg` on your PATH (required by
Whisper/moviepy), and a CUDA-capable GPU for training (CPU works for
inference, but training AraBERT on CPU is impractically slow).

**[العربية]**
**المتطلبات**: Python 3.10+، و`ffmpeg` مضافة إلى PATH (مطلوبة لـ
Whisper/moviepy)، ومعالج رسومي (GPU) داعم لـ CUDA للتدريب (المعالجة
المركزية CPU تكفي للاستدلال فقط، أما تدريب AraBERT عليها فبطيء جدًا
عمليًا).

```bash
git clone https://github.com/eahmeddarwish/arabic-emotion-detector.git
cd arabic-emotion-detector
pip install -r requirements.txt
```

### Option 1: Use the published model directly | استخدام النموذج المنشور مباشرة

No training needed — the fine-tuned text-emotion model is already published at
[`engdarwish/Arabic_Multimodal_Emotion_Detection`](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection)
and loads automatically:

```bash
python src/4_emotion_analysis_system.py --url "https://youtube.com/watch?v=..."
# or / أو
python src/4_emotion_analysis_system.py --video path/to/video.mp4
```

This produces `Emotion_Results.xlsx`, `emotions.srt`, and (if `moviepy`/`ffmpeg`
succeed) `video_with_emotions.mp4` in your working directory — take a
screenshot of the last one to see the real overlay in action.

### Option 2: Train the model from scratch | تدريب النموذج من الصفر

**[English]**
Only needed if you want to fine-tune on **your own** labeled data instead of
the published model. Put your labeled `.xlsx` files in `raw_annotations/`
first — see **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** for the
exact file format required, what each step's output means, and a
troubleshooting table. Short version:

**[العربية]**
مطلوب فقط إذا كنت تريد إعادة التدريب على بياناتك الموسومة **الخاصة** بدلاً
من النموذج المنشور. ضع ملفات `.xlsx` الموسومة في `raw_annotations/` أولاً —
راجع **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** لصيغة الملف الدقيقة
المطلوبة، ومعنى مخرجات كل خطوة، وجدول لاستكشاف الأخطاء. النسخة المختصرة:

```bash
# 1. Turn raw annotated Excel files into a clean, split dataset
python src/1_data_aggregation.py

# 2. Train (pick one)
python src/2_train_model.py --mode normal
python src/2_train_model.py --mode weighted

# 3. Evaluate
python src/3_evaluate_model.py --model ./arabert_emotion_weighted_final --tag weighted
python src/3_evaluate_model.py --compare-baselines
```

If `raw_annotations/` is missing or empty, step 1 now exits immediately with
a message pointing you back to the guide instead of crashing uninformatively.

---

## 📊 Dataset & Labeling | البيانات والتوسيم

**[English]**
- **1,436** labeled text segments were collected and reviewed across 14
  annotation batches.
- Each batch was labeled by up to two independent human raters, with a
  third arbitrator resolving disagreements. Some batches were
  single-rater or system-pre-labeled where a second rater wasn't
  available.
- **Inter-rater reliability**: Cohen's Kappa = **0.668** ("good"
  agreement, per the standard interpretation scale) computed on the 57
  segments both raters independently labeled — a meaningful check that
  the label taxonomy is actually usable by more than one person, not
  just self-consistent.
- Split stratified 70/15/15 → **1,005 train / 215 val / 216 test**.

**[العربية]**
- تم جمع ومراجعة **١٤٣٦** مقطعًا نصيًا موسومًا عبر ١٤ دفعة توسيم.
- كل دفعة وسمها ما يصل إلى مُقيِّمَين بشريَّين مستقلَّين، مع محكَّم ثالث
  يحسم أي اختلاف. بعض الدفعات كانت بمُقيِّم واحد أو موسومة مسبقًا من
  النظام عند عدم توفر مُقيِّم ثانٍ.
- **موثوقية الاتفاق بين المُقيِّمَين**: قيمة Cohen's Kappa = **٠.٦٦٨**
  (اتفاق "جيد" وفق مقياس التفسير المعتمد)، محسوبة على ٥٧ مقطعًا وسمه
  المُقيِّمان كلاهما بشكل مستقل — وهذا تأكيد فعلي بأن تصنيف المشاعر
  قابل للاستخدام من أكثر من شخص، لا مجرد اتساق ذاتي.
- تقسيم طبقي ٧٠/١٥/١٥ → **١٠٠٥ تدريب / ٢١٥ تحقق / ٢١٦ اختبار**.

| Label source / مصدر التوسيم | Segments / عدد المقاطع |
|---|---|
| Human judged — raters disagreed, arbitrator decided / حسم بشري بعد اختلاف | 746 |
| Human pre-labeled / موسوم بشريًا مسبقًا | 587 |
| Human raters agreed / اتفاق المُقيِّمَين | 42 |
| Machine fallback — no human label available / بديل آلي | 34 |
| Single human rater only / مُقيِّم بشري واحد فقط | 27 |

| Emotion / الشعور | Segments / المقاطع | Share / النسبة |
|---|---|---|
| Sadness / حزن | 367 | 25.6% |
| Joy / فرح | 357 | 24.9% |
| Anger / غضب | 268 | 18.7% |
| Surprise / دهشة | 202 | 14.1% |
| Anxiety / قلق | 73 | 5.1% |
| Fear / خوف | 71 | 4.9% |
| Neutral / حياد | 53 | 3.7% |
| Disgust / اشمئزاز | 45 | 3.1% |

---

## 🏆 Model Training & Results | تدريب النموذج والنتائج

**[English]**
Two AraBERT variants were trained and compared on the same held-out test set:

**[العربية]**
تم تدريب نسختين من AraBERT ومقارنتهما على نفس مجموعة الاختبار:

| Variant / النسخة | Epochs / الحقب | Loss / الخسارة | Test accuracy / دقة الاختبار | Macro F1 |
|---|---|---|---|---|
| Normal / عادية | 5 | standard cross-entropy | **57%** | 0.33 |
| Class-weighted / موزونة حسب الفئة | 10 | class-weighted cross-entropy | 55% | **0.43** |

**Confusion matrices — real test-set output, not illustrative:**

<table>
<tr>
<td align="center" width="50%"><img src="docs/confusion_matrix_normal.png" alt="Normal model confusion matrix"><br><sub>Normal model / النموذج العادي</sub></td>
<td align="center" width="50%"><img src="docs/confusion_matrix_weighted.png" alt="Class-weighted model confusion matrix"><br><sub>Class-weighted model / النموذج الموزون</sub></td>
</tr>
</table>

**[English]**
The class-weighted model trades a couple of points of raw accuracy for a
substantially better macro F1 — because raw accuracy on this dataset is
dominated by the two majority classes (joy, sadness). Per-class F1 tells
the real story:

**[العربية]**
النموذج الموزون يضحي ببضع نقاط من الدقة الخام مقابل Macro F1 أفضل بكثير
— لأن الدقة الخام في هذه البيانات تهيمن عليها الفئتان الأكثر تكرارًا
(الفرح والحزن). دقة كل فئة على حدة (F1) توضّح الصورة الحقيقية:

| Emotion / الشعور | Normal F1 | Weighted F1 |
|---|---|---|
| Anger / غضب | 0.43 | 0.33 |
| Anxiety / قلق | 0.25 | 0.40 |
| Disgust / اشمئزاز | 0.00 | 0.20 |
| Fear / خوف | 0.00 | 0.32 |
| Joy / فرح | 0.72 | 0.74 |
| Neutral / حياد | 0.00 | 0.21 |
| Sadness / حزن | 0.63 | 0.59 |
| Surprise / دهشة | 0.65 | 0.65 |

**[English]**
Without class weighting, the model simply never predicts disgust, fear,
or neutral (F1 = 0.00 on all three — it defaults to the majority
classes). Weighting the loss by inverse class frequency makes those rare
emotions learnable at the cost of a small amount of accuracy on the
common ones. That trade-off is the right one for a system meant to flag
the full emotional range of a conversation, not just get the easy cases
right.

**Honest context**: with only ~1,400 labeled segments, this is a modest
dataset for an 8-class problem — the numbers above are what a real,
held-out test set actually produced, not cherry-picked. As a sanity
check, classic TF-IDF + ML baselines (Logistic Regression, Linear SVC,
Random Forest, Naive Bayes) were also trained on the same split for
comparison; all of them overfit hard (train F1 up to 1.00, test F1
0.19–0.29) or scored below the fine-tuned transformer, confirming the
AraBERT approach generalizes better even on limited data.

**[العربية]**
بدون الموازنة، النموذج لا يتنبأ إطلاقًا بالاشمئزاز أو الخوف أو الحياد
(F1 = صفر لكل منها — يميل تلقائيًا للفئات الأكثر شيوعًا). موازنة
الخسارة حسب تكرار الفئة العكسي تجعل هذه المشاعر النادرة قابلة للتعلّم
مقابل خسارة بسيطة في دقة الفئات الشائعة — وهذا هو الخيار الصحيح لنظام
يهدف لرصد المدى الكامل للمشاعر في المحادثة، لا فقط الحالات السهلة.

**بصراحة تامة**: بحجم بيانات ~١٤٠٠ مقطع فقط، هذه بيانات متواضعة لمسألة
٨ فئات — الأرقام أعلاه هي ما أنتجته فعليًا مجموعة اختبار منفصلة حقيقية،
وليست مُنتقاة. وكفحص إضافي، تم تدريب نماذج تعلّم آلي كلاسيكية قائمة على
TF-IDF (Logistic Regression، Linear SVC، Random Forest، Naive Bayes) على
نفس التقسيم للمقارنة؛ جميعها إما بالغت في التخصيص (Overfitting) بشدة
(F1 التدريب يصل إلى ١.٠٠، لكن F1 الاختبار ٠.١٩–٠.٢٩) أو كانت أضعف من
نموذج AraBERT المدرَّب، ما يؤكد أن نهج AraBERT يعمّم بشكل أفضل حتى مع
بيانات محدودة.

---

## ⚙️ Configuration | الإعدادات

**[English]** Key parameters live as named constants at the top of each script — nothing is buried in magic numbers:

**[العربية]** المعاملات الأساسية موجودة كثوابت مسمّاة أعلى كل نص برمجي — لا شيء مخفي كأرقام سحرية:

| Setting / الإعداد | Default / القيمة الافتراضية | Where / أين | Notes / ملاحظات |
|---|---|---|---|
| `TEXT_MODEL` | `engdarwish/Arabic_Multimodal_Emotion_Detection` | `4_emotion_analysis_system.py` | Falls back to a public multilingual model if unreachable |
| `TEXT_WEIGHT` / `VISUAL_WEIGHT` | `0.6` / `0.4` | `4_emotion_analysis_system.py` | Fusion weighting between text and facial emotion |
| `MODEL_NAME` | `aubmindlab/bert-base-arabertv2` | `2_train_model.py` | Base checkpoint fine-tuned for emotion classification |
| `--mode normal` / `--mode weighted` | `normal` | `2_train_model.py` | 5 vs. 10 epochs, plain vs. class-weighted loss |
| `RATER_1_PATTERN` / `RATER_2_PATTERN` / `JUDGE_PATTERN` | `rater_1` / `rater_2` / `judge` | `1_data_aggregation.py` | Column-name patterns for your own raw annotation files |
| `MAX_LEN` | `128` tokens | `2_train_model.py`, `3_evaluate_model.py` | Tokenizer truncation length |

---

## 🔒 Privacy & Ethics Notes | ملاحظات الخصوصية والأخلاقيات

**[English]**
- No raw video footage, personal names, or annotator identities are
  included in this repository — only code and aggregate statistics.
- The `1_data_aggregation.py` column patterns (`rater_1`, `rater_2`,
  `judge`) are generic placeholders; point them at whatever your own raw
  annotation files use.
- The harmful-content keyword lists are a transparent, easily-audited
  complement to the hate-speech classifier — not a substitute for it —
  and, like any keyword list, can both over- and under-trigger.
- This is a research/hobbyist project, not a moderation product; it is
  not intended to make unsupervised decisions about real people, and
  any use on real footage should keep a human in the loop.

**[العربية]**
- لا توجد أي لقطات فيديو خام، أو أسماء شخصية، أو هويات مُقيِّمين في هذا
  المستودع — فقط الأكواد والإحصاءات الإجمالية.
- أنماط الأعمدة في `1_data_aggregation.py` (`rater_1`، `rater_2`،
  `judge`) عناصر نائبة عامة؛ وجّهها لما تستخدمه ملفات التوسيم الخام
  الخاصة بك.
- قوائم الكلمات المفتاحية للمحتوى الضار طبقة شفافة وسهلة المراجعة
  مكمّلة لنموذج كشف خطاب الكراهية — وليست بديلاً عنه — وكأي قائمة كلمات
  مفتاحية قد تُفرط أو تُقصّر في الرصد أحيانًا.
- هذا مشروع بحثي شخصي، وليس منتج إشراف على محتوى؛ لا يُقصد منه اتخاذ
  قرارات غير مُراقَبة بشأن أشخاص حقيقيين، وأي استخدام على لقطات حقيقية
  ينبغي أن يبقي إنسانًا في حلقة المراجعة.

---

## ⚠️ Honest Limitations | القيود الصادقة

**[English]**
- The dataset (~1,400 segments) is small for an 8-class problem; rare
  classes (disgust, neutral, fear) have limited support even after class
  weighting.
- Facial-emotion analysis assumes one clearly visible face per frame and
  will be unreliable on multi-person, low-light, or heavily obscured
  footage.
- This is a research/hobbyist project, not a moderation product.

**[العربية]**
- حجم البيانات (~١٤٠٠ مقطع) صغير لمسألة ٨ فئات؛ الفئات النادرة
  (اشمئزاز، حياد، خوف) دعمها محدود حتى بعد الموازنة.
- تحليل تعبير الوجه يفترض وجود وجه واحد واضح في كل إطار، وسيكون أقل
  دقة مع لقطات متعددة الأشخاص أو ضعيفة الإضاءة أو محجوبة جزئيًا.
- هذا مشروع بحثي شخصي، وليس منتج إشراف على محتوى.

---

## 🗺️ Roadmap | خطة التطوير

- [x] **Phase 1** — Aggregated, IRR-validated dataset + AraBERT fine-tuning (normal + class-weighted) *(current)* / بيانات مجمَّعة والتحقق من موثوقيتها + تدريب AraBERT
- [x] **Phase 1** — Full multimodal pipeline: text + face + hate-speech screening / نظام متعدد الوسائط كامل
- [ ] **Phase 2** — Grow the labeled dataset beyond ~1,400 segments / توسيع البيانات الموسومة
- [ ] **Phase 3** — Multi-face tracking for group conversations / تتبّع أكثر من وجه للمحادثات الجماعية
- [ ] **Phase 4** — Replace the keyword harm-screen with a second fine-tuned classifier / استبدال طبقة الكلمات المفتاحية بنموذج مُصنَّف ثانٍ
- [ ] **Phase 5** — Package the final pipeline as a simple web demo / تغليف النظام كعرض تجريبي على الويب

---

## 🙏 Acknowledgments | شكر وتقدير

**[English]**
Raw video footage used during dataset collection was contributed by a
small number of collaborators; their role was limited to
filming/sourcing that footage. All system design, data-aggregation
logic, model training, evaluation, and the final pipeline are the
author's own work.

**[العربية]**
بعض لقطات الفيديو الخام المستخدمة في جمع البيانات ساهم بها عدد قليل من
المتعاونين، ودورهم اقتصر على التصوير/جمع تلك اللقطات فقط. تصميم النظام
بالكامل، ومنطق تجميع البيانات، وتدريب النموذج وتقييمه، والنظام النهائي —
كلها من عملي الشخصي.

---

## 👤 Author | المطور

<div align="center">

**Ahmed Darwish**

*Electrical & Computer Engineer | Python · Arduino · Raspberry Pi · AI/ML*

[![Email](https://img.shields.io/badge/Email-eahmeddarwish%40gmail.com-EA4335?logo=gmail&logoColor=white)](mailto:eahmeddarwish@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-eahmeddarwish-181717?logo=github)](https://github.com/eahmeddarwish)
[![HuggingFace](https://img.shields.io/badge/🤗_Hugging_Face-engdarwish-FFD21E)](https://huggingface.co/engdarwish)

</div>

---

## 📄 License | الترخيص

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details. No financial gain; published purely as an open-source portfolio project.

```
MIT License — Copyright (c) 2026 Ahmed Darwish
Free to use, modify, and distribute with attribution.
```

مرخَّص هذا المشروع بموجب **رخصة MIT** — راجع [LICENSE](LICENSE) للتفاصيل. لا يوجد أي مكسب مادي؛ نُشر فقط كمشروع شخصي مفتوح المصدر ضمن ملف الأعمال.

---

<div align="center">

⭐ **If this project helped you, please give it a star on GitHub!** ⭐

*Made with ❤️ by Ahmed Darwish*

</div>
