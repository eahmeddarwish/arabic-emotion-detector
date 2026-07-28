<div align="center">

# Arabic Multimodal Emotion & Harmful-Content Detection

**Fusing what's *said* with what's *shown* to understand emotion — and flag harm — in Arabic video, end to end.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model](https://img.shields.io/badge/🤗%20Model-AraBERT%20fine--tuned-yellow)](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20%2F%20Portfolio-blue)]()

</div>

---

## Overview

This project watches an Arabic-language video and, for every spoken
segment, works out **what emotion is being expressed** — by fusing what
was *said* (text, transcribed with Whisper) with what was *shown* (facial
expression, via DeepFace) — and flags **bullying, discriminatory, or
hateful language** along the way. The output is a color-coded Excel
report, an SRT subtitle file, and an optional video with a live emotion
overlay.

This is a personal, non-commercial, open-source project. The system
design, the data-aggregation and label-resolution logic, model training
and evaluation, and the final multimodal pipeline are all my own work. A
small amount of raw video footage used during dataset collection was
contributed by others; that raw footage is intentionally **not**
included in this repository — only the code is.

<div align="center">

![Pipeline architecture — video in, transcription, dual text/visual emotion analysis, hate-speech screening, weighted fusion, three outputs](docs/architecture.png)

</div>

## Table of contents

- [What it does](#what-it-does)
- [Why a custom-trained model](#why-a-custom-trained-model-not-an-off-the-shelf-one)
- [Dataset & labeling](#dataset--labeling)
- [Model training & results](#model-training--results)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)
- [النسخة العربية](#بالعربية)

## What it does

1. **Transcribe** — Whisper (`medium`, Arabic) turns the audio into
   timestamped text segments, refined with silence-aware re-segmentation
   so segments align with natural pauses rather than raw ASR chunking.
2. **Understand the text** — a fine-tuned AraBERT model
   (`aubmindlab/bert-base-arabertv2`, further trained on this project's own
   labeled Arabic-emotion dataset — [published on Hugging Face](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection))
   scores each segment across 8 emotions.
3. **Understand the face** — DeepFace samples 5 frames per segment and
   scores the visible facial emotion.
4. **Fuse** — text and visual scores are combined (60% text / 40% visual)
   into one final emotion per segment.
5. **Screen for harm** — a dedicated Arabic hate-speech classifier
   (`Hate-speech-CNERG/dehatebert-mono-arabic`) plus a transparent
   keyword layer flag bullying, discrimination, explicit/implicit hate,
   incitement, and aggression.
6. **Report** — everything is written out as a formatted Excel sheet, an
   SRT subtitle file, and (optionally) a video with the result burned in
   as an on-screen overlay.

## Why a custom-trained model, not an off-the-shelf one

Off-the-shelf Arabic sentiment models are almost all binary
(positive/negative) or 3-class. This project needed 8 fine-grained
emotions (joy, sadness, anger, fear, anxiety, disgust, surprise, neutral),
so the text-emotion model had to be trained from scratch on a
purpose-built, human-labeled Arabic dataset — see
[`src/1_data_aggregation.py`](src/1_data_aggregation.py) and
[`src/2_train_model.py`](src/2_train_model.py).

## Dataset & labeling

- **1,436** labeled text segments were collected and reviewed across 14
  annotation batches.
- Each batch was labeled by up to two independent human raters, with a
  third arbitrator resolving disagreements. Some batches were single-rater
  or system-pre-labeled where a second rater wasn't available.
- **Inter-rater reliability**: Cohen's Kappa = **0.668** ("good"
  agreement, per the standard interpretation scale) computed on the 57
  segments both raters independently labeled — a meaningful check that
  the label taxonomy is actually usable by more than one person, not just
  self-consistent.
- After deduplication and validation, the final labeled dataset used for
  training/evaluation:

  | Label source | Segments |
  |---|---|
  | Human judged (raters disagreed, arbitrator decided) | 746 |
  | Human pre-labeled | 587 |
  | Human raters agreed | 42 |
  | Machine fallback (no human label available) | 34 |
  | Single human rater only | 27 |

  | Emotion | Segments | Share |
  |---|---|---|
  | Sadness | 367 | 25.6% |
  | Joy | 357 | 24.9% |
  | Anger | 268 | 18.7% |
  | Surprise | 202 | 14.1% |
  | Anxiety | 73 | 5.1% |
  | Fear | 71 | 4.9% |
  | Neutral | 53 | 3.7% |
  | Disgust | 45 | 3.1% |

- Split stratified 70/15/15 → **1,005 train / 215 val / 216 test**.

## Model training & results

Two AraBERT variants were trained and compared on the same held-out test set:

| Variant | Epochs | Loss | Test accuracy | Macro F1 |
|---|---|---|---|---|
| Normal | 5 | standard cross-entropy | **57%** | 0.33 |
| Class-weighted | 10 | class-weighted cross-entropy | 55% | **0.43** |

The class-weighted model trades a couple of points of raw accuracy for a
substantially better macro F1 — because raw accuracy on this dataset is
dominated by the two majority classes (joy, sadness). Per-class F1 tells
the real story:

| Emotion | Normal F1 | Weighted F1 |
|---|---|---|
| Anger | 0.43 | 0.33 |
| Anxiety | 0.25 | 0.40 |
| Disgust | 0.00 | 0.20 |
| Fear | 0.00 | 0.32 |
| Joy | 0.72 | 0.74 |
| Neutral | 0.00 | 0.21 |
| Sadness | 0.63 | 0.59 |
| Surprise | 0.65 | 0.65 |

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

Confusion matrices for both models are in [`docs/`](docs/).

## Project structure

```
arabic-emotion-detector/
├── src/
│   ├── 1_data_aggregation.py        # raw annotations -> clean labeled dataset + train/val/test split
│   ├── 2_train_model.py             # AraBERT fine-tuning (normal or class-weighted)
│   ├── 3_evaluate_model.py          # test-set evaluation, confusion matrix, baseline comparison
│   └── 4_emotion_analysis_system.py # final video -> Excel/SRT/overlay pipeline
├── docs/
│   ├── architecture.png
│   ├── confusion_matrix_normal.png
│   └── confusion_matrix_weighted.png
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Getting started

**Prerequisites**: Python 3.10+, `ffmpeg` on your PATH (required by
Whisper/moviepy), and a CUDA-capable GPU for training (CPU works for
inference, but training AraBERT on CPU is impractically slow).

```bash
git clone https://github.com/eahmeddarwish/arabic-emotion-detector.git
cd arabic-emotion-detector
pip install -r requirements.txt
```

```bash
# 1. Turn raw annotated Excel files into a clean, split dataset
python src/1_data_aggregation.py

# 2. Train (pick one)
python src/2_train_model.py --mode normal
python src/2_train_model.py --mode weighted

# 3. Evaluate
python src/3_evaluate_model.py --model ./arabert_emotion_weighted_final --tag weighted
python src/3_evaluate_model.py --compare-baselines

# 4. Run the full system on a video
python src/4_emotion_analysis_system.py --url "https://youtube.com/watch?v=..."
# or
python src/4_emotion_analysis_system.py --video path/to/video.mp4
```

Prefer not to train from scratch? The already fine-tuned text-emotion
model is published at
[`engdarwish/Arabic_Multimodal_Emotion_Detection`](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection)
on Hugging Face and is loaded automatically by
`4_emotion_analysis_system.py`.

## Limitations

- The dataset (~1,400 segments) is small for an 8-class problem; rare
  classes (disgust, neutral, fear) have limited support even after class
  weighting.
- Facial-emotion analysis assumes one clearly visible face per frame and
  will be unreliable on multi-person, low-light, or heavily obscured
  footage.
- The harmful-content keyword lists are a transparent, easily-audited
  complement to the hate-speech classifier — not a substitute for it —
  and, like any keyword list, can both over- and under-trigger.
- This is a research/hobbyist project, not a moderation product; it is
  not intended to make unsupervised decisions about real people.

## Roadmap

- [ ] Grow the labeled dataset beyond ~1,400 segments to improve rare-class F1
- [ ] Multi-face tracking so group conversations don't collapse to one visual signal
- [ ] Swap the keyword-based harm screen for a second fine-tuned classifier
- [ ] Package the final pipeline as a simple web demo

## Acknowledgments

Raw video footage used during dataset collection was contributed by a
small number of collaborators; their role was limited to filming/sourcing
that footage. All system design, data-aggregation logic, model training,
evaluation, and the final pipeline are the author's own work. No raw
footage or personal names are included in this repository.

## Author

**Ahmed Darwish** — [engdarwish.com](https://engdarwish.com)

## License

MIT — see [LICENSE](LICENSE). No financial gain; published purely as an
open-source portfolio project.

---

## بالعربية

### كشف المشاعر المتعدد الوسائط والمحتوى الضار في الفيديوهات العربية

نظام متكامل يشاهد فيديو باللغة العربية، ولكل مقطع كلام يحدد **المشاعر
المعبَّر عنها** — من خلال دمج ما قيل (النص، بعد تفريغه صوتيًا باستخدام
Whisper) مع ما ظهر (تعبيرات الوجه، باستخدام DeepFace) — ويكشف عن أي
**تنمّر أو تمييز أو خطاب كراهية** أثناء ذلك. الناتج هو تقرير إكسل ملوّن
حسب الشعور، وملف ترجمة SRT، وفيديو اختياري بشرح مباشر للمشاعر فوق الصورة.

هذا مشروع شخصي، غير ربحي، ومفتوح المصدر بالكامل. تصميم النظام، ومنطق
تجميع البيانات وحسم التصنيف النهائي، وتدريب النموذج وتقييمه، والنظام
النهائي متعدد الوسائط — كل هذا من عملي الشخصي. جزء صغير من لقطات الفيديو
الخام المستخدمة في جمع البيانات ساهم به آخرون أثناء التصوير فقط؛ هذه
اللقطات الخام لم تُدرَج عمدًا في هذا المستودع — الأكواد فقط هي المنشورة.

<div align="center">

![مخطط النظام — دخول الفيديو، التفريغ الصوتي، تحليل النص والصورة، فحص خطاب الكراهية، الدمج الموزون، ثم ثلاثة مخرجات](docs/architecture.png)

</div>

### آلية العمل

١. **تفريغ صوتي** — Whisper (نموذج medium، عربي) يحوّل الصوت إلى مقاطع
نصية موقّتة، مع إعادة تجزئة تعتمد على فترات الصمت لتتماشى المقاطع مع
وقفات الحديث الطبيعية.

٢. **فهم النص** — نموذج AraBERT مدرَّب خصيصًا (`aubmindlab/bert-base-arabertv2`
مع تدريب إضافي على بيانات المشروع الخاصة، و[منشور على Hugging Face](https://huggingface.co/engdarwish/Arabic_Multimodal_Emotion_Detection))
يحدد درجة كل مقطع على ٨ مشاعر.

٣. **فهم الوجه** — DeepFace يأخذ ٥ إطارات لكل مقطع ويحلل تعبير الوجه.

٤. **الدمج** — درجات النص والصورة تُدمج (٦٠٪ نص / ٤٠٪ صورة) في شعور نهائي
واحد لكل مقطع.

٥. **الكشف عن الضرر** — نموذج مخصص لكشف خطاب الكراهية العربي
(`Hate-speech-CNERG/dehatebert-mono-arabic`) بالإضافة إلى طبقة كلمات
مفتاحية شفافة تكشف التنمّر والتمييز وخطاب الكراهية الصريح والضمني
والتحريض والعدوانية.

٦. **التقرير** — كل هذا يُصدَّر كملف إكسل منسّق، وملف ترجمة SRT، وفيديو
اختياري بشرح المشاعر مطبوع على الصورة.

### لماذا نموذج مدرَّب خصيصًا وليس نموذجًا جاهزًا

معظم نماذج تحليل المشاعر العربية الجاهزة ثنائية (إيجابي/سلبي) أو ثلاثية.
هذا المشروع احتاج ٨ مشاعر دقيقة (فرح، حزن، غضب، خوف، قلق، اشمئزاز، دهشة،
حياد)، لذلك كان لا بد من تدريب نموذج النص من الصفر على بيانات عربية
موسومة يدويًا ومصمَّمة خصيصًا لهذا الغرض — راجع
[`src/1_data_aggregation.py`](src/1_data_aggregation.py) و
[`src/2_train_model.py`](src/2_train_model.py).

### البيانات والتوسيم

- تم جمع ومراجعة **١٤٣٦** مقطعًا نصيًا موسومًا عبر ١٤ دفعة توسيم.
- كل دفعة وسمها ما يصل إلى مُقيِّمَين بشريَّين مستقلَّين، مع محكَّم ثالث
  يحسم أي اختلاف. بعض الدفعات كانت بمُقيِّم واحد أو موسومة مسبقًا من
  النظام عند عدم توفر مُقيِّم ثانٍ.
- **موثوقية الاتفاق بين المُقيِّمَين**: قيمة Cohen's Kappa = **٠.٦٦٨**
  (اتفاق "جيد" وفق مقياس التفسير المعتمد)، محسوبة على ٥٧ مقطعًا وسمه
  المُقيِّمان كلاهما بشكل مستقل — وهذا تأكيد فعلي بأن تصنيف المشاعر
  قابل للاستخدام من أكثر من شخص، لا مجرد اتساق ذاتي.
- بعد إزالة التكرار والتحقق، توزيع البيانات النهائية المستخدمة في
  التدريب والتقييم موضّح في الجدول الإنجليزي أعلاه.
- تقسيم طبقي ٧٠/١٥/١٥ → **١٠٠٥ تدريب / ٢١٥ تحقق / ٢١٦ اختبار**.

### تدريب النموذج والنتائج

تم تدريب نسختين من AraBERT ومقارنتهما على نفس مجموعة الاختبار:

| النسخة | عدد الحقب | الخسارة | دقة الاختبار | Macro F1 |
|---|---|---|---|---|
| عادية | ٥ | Cross-Entropy عادية | **٥٧٪** | ٠.٣٣ |
| موزونة حسب الفئة | ١٠ | Cross-Entropy موزونة | ٥٥٪ | **٠.٤٣** |

النموذج الموزون يضحي ببضع نقاط من الدقة الخام مقابل Macro F1 أفضل بكثير
— لأن الدقة الخام في هذه البيانات تهيمن عليها الفئتان الأكثر تكرارًا
(الفرح والحزن). بدون الموازنة، النموذج لا يتنبأ إطلاقًا بالاشمئزاز أو
الخوف أو الحياد (F1 = صفر لكل منها). موازنة الخسارة حسب تكرار الفئة
العكسي تجعل هذه المشاعر النادرة قابلة للتعلّم مقابل خسارة بسيطة في دقة
الفئات الشائعة — وهذا هو الخيار الصحيح لنظام يهدف لرصد المدى الكامل
للمشاعر في المحادثة، لا فقط الحالات السهلة.

**بصراحة تامة**: بحجم بيانات ~١٤٠٠ مقطع فقط، هذه بيانات متواضعة لمسألة
٨ فئات — الأرقام أعلاه هي ما أنتجته فعليًا مجموعة اختبار منفصلة حقيقية،
وليست مُنتقاة. وكفحص إضافي، تم تدريب نماذج تعلّم آلي كلاسيكية قائمة على
TF-IDF (Logistic Regression، Linear SVC، Random Forest، Naive Bayes) على
نفس التقسيم للمقارنة؛ جميعها إما بالغت في التخصيص (Overfitting) بشدة
(F1 التدريب يصل إلى ١.٠٠، لكن F1 الاختبار ٠.١٩–٠.٢٩) أو كانت أضعف من
نموذج AraBERT المدرَّب، ما يؤكد أن نهج AraBERT يعمّم بشكل أفضل حتى مع
بيانات محدودة.

مصفوفات الالتباس (Confusion Matrices) لكلا النموذجين موجودة في
[`docs/`](docs/).

### هيكل المشروع

نفس الهيكل الموضّح في القسم الإنجليزي أعلاه (`src/` لأكواد التجميع
والتدريب والتقييم والنظام النهائي، `docs/` للمخطط ومصفوفات الالتباس).

### التشغيل

راجع قسم *Getting started* بالإنجليزية أعلاه لأوامر التثبيت والتشغيل
الكاملة (نفس الأوامر تعمل بغض النظر عن اللغة).

### القيود

- حجم البيانات (~١٤٠٠ مقطع) صغير لمسألة ٨ فئات؛ الفئات النادرة (اشمئزاز،
  حياد، خوف) دعمها محدود حتى بعد الموازنة.
- تحليل تعبير الوجه يفترض وجود وجه واحد واضح في كل إطار، وسيكون أقل
  دقة مع لقطات متعددة الأشخاص أو ضعيفة الإضاءة أو محجوبة جزئيًا.
- قوائم الكلمات المفتاحية للمحتوى الضار طبقة شفافة وسهلة المراجعة مكمّلة
  لنموذج كشف خطاب الكراهية — وليست بديلاً عنه — وكأي قائمة كلمات مفتاحية
  قد تُفرط أو تُقصّر في الرصد أحيانًا.
- هذا مشروع بحثي شخصي، وليس منتج إشراف على محتوى؛ لا يُقصد منه اتخاذ
  قرارات غير مُراقَبة بشأن أشخاص حقيقيين.

### خارطة الطريق

- توسيع البيانات الموسومة إلى أكثر من ~١٤٠٠ مقطع لتحسين أداء الفئات النادرة.
- تتبّع أكثر من وجه في الإطار الواحد حتى لا تنهار المحادثات الجماعية إلى إشارة بصرية واحدة.
- استبدال طبقة الكلمات المفتاحية بنموذج مُصنَّف ثانٍ مُدرَّب خصيصًا لكشف الضرر.
- تغليف النظام النهائي كعرض تجريبي (Demo) على الويب.

### شكر وتقدير

بعض لقطات الفيديو الخام المستخدمة في جمع البيانات ساهم بها عدد قليل من
المتعاونين، ودورهم اقتصر على التصوير/جمع تلك اللقطات فقط. تصميم النظام
بالكامل، ومنطق تجميع البيانات، وتدريب النموذج وتقييمه، والنظام النهائي —
كلها من عملي الشخصي. لا توجد أي لقطات خام أو أسماء شخصية في هذا المستودع.

### المؤلف

**أحمد درويش** — [engdarwish.com](https://engdarwish.com)

### الترخيص

MIT — راجع [LICENSE](LICENSE). لا يوجد أي مكسب مادي؛ نُشر فقط كمشروع
شخصي مفتوح المصدر ضمن ملف الأعمال (portfolio).
