# Training & Data Preparation Guide | دليل التدريب وتجهيز البيانات

**[English]**
This guide is for anyone who wants to **retrain the emotion-classification
model on their own labeled data**, rather than using the pre-trained model
published on Hugging Face. If you just want to *run* the pipeline on a video,
you don't need any of this — see the main [README Quick Start](../README.md#-quick-start--البدء-السريع),
Option 1.

**[العربية]**
هذا الدليل موجّه لمن يريد **إعادة تدريب نموذج تصنيف المشاعر على بياناته
الموسومة الخاصة**، بدلاً من استخدام النموذج المُدرَّب مسبقًا المنشور على
Hugging Face. إذا كنت تريد فقط **تشغيل** خط الأنابيب على فيديو، فلا تحتاج
لأي من هذا — راجع [البدء السريع في README الرئيسي](../README.md#-quick-start--البدء-السريع)،
الخيار الأول.

---

## 1. Which path do I need? | أي مسار أحتاجه؟

**[English]**

| You want to... | Do this |
|---|---|
| Analyze videos with the existing model | Use **Option 1** in the README — no training needed. |
| Fine-tune on *your own* labeled Arabic text | Follow this guide from step 2 onward. |
| Understand how the published model's numbers were produced | Read [Dataset & Labeling](../README.md#-dataset--labeling--البيانات-والتوسيم) and [Model Training & Results](../README.md#-model-training--results--تدريب-النموذج-والنتائج) in the README — that's this exact pipeline, run once. |

**[العربية]**

| تريد أن... | افعل هذا |
|---|---|
| تحلل فيديوهات بالنموذج الحالي | استخدم **الخيار الأول** في README — لا حاجة للتدريب. |
| تُدرِّب النموذج على نصوص عربية موسومة **خاصة بك** | اتبع هذا الدليل من الخطوة الثانية فصاعدًا. |
| تفهم كيف نتجت أرقام النموذج المنشور | راجع قسمي [البيانات والتوسيم](../README.md#-dataset--labeling--البيانات-والتوسيم) و[تدريب النموذج والنتائج](../README.md#-model-training--results--تدريب-النموذج-والنتائج) في README — هما نفس خط الأنابيب هذا، مُشغَّل مرة واحدة. |

---

## 2. Required raw data format | صيغة البيانات الخام المطلوبة

**[English]**
`src/1_data_aggregation.py` expects a folder named `raw_annotations/` in the
project root, containing one or more `.xlsx` files (one per labeling batch —
subfolders are fine, the script walks recursively). Each file **must** have:

- a `text` column (the Arabic text segment to classify), and
- at least one recognizable emotion-label column.

The script recognizes an emotion column by matching any of these column-name
hints (case-insensitive, substring match): `rater_1`, `rater_2`, `judge`,
`final_emotion`, `text_emotion`, `text emotion`. You have two practical
options:

1. **Two-rater format** (what this project used): columns matching the regex
   patterns configured at the top of `1_data_aggregation.py` —
   `RATER_1_PATTERN = r"\brater_1\b"`, `RATER_2_PATTERN = r"\brater_2\b"` —
   plus an optional `judge` column for cases where the two raters disagree.
   Rename your own annotator columns to match these patterns, or edit the
   patterns to match your column names.
2. **Pre-labeled format** (simpler, single label per row): a column named
   `final_emotion` (or containing `text_emotion` / `text emotion`) with one
   resolved label per row. This skips the inter-rater agreement logic
   entirely and is the easiest way to bring in your own dataset if you don't
   have multiple annotators.

Every label value must be one of the 8 valid emotions (or a recognized
variant/typo — see `LABEL_MAP` in the script, e.g. `"happy"` and
`"happiness"` both map to `"joy"`):

```
sadness · joy · anger · surprise · anxiety · fear · disgust · neutral
```

Anything else (blank, unrecognized word, or explicitly mapped to `None` such
as `"sarcasm"`/`"hate"` in the default `LABEL_MAP`) is dropped as unlabeled
for that row's column.

**[العربية]**
يتوقع `src/1_data_aggregation.py` وجود مجلد باسم `raw_annotations/` في جذر
المشروع، يحتوي على ملف أو أكثر بصيغة `.xlsx` (ملف واحد لكل دفعة توسيم —
المجلدات الفرعية مقبولة، فالسكربت يبحث بشكل متكرر). كل ملف **يجب** أن يحتوي:

- عمود `text` (المقطع النصي العربي المراد تصنيفه)، و
- عمود واحد على الأقل يمكن التعرف عليه كعمود توسيم للمشاعر.

يتعرف السكربت على عمود المشاعر عبر مطابقة أي من هذه التلميحات في اسم العمود
(غير حساسة لحالة الأحرف، مطابقة جزئية): `rater_1`، `rater_2`، `judge`،
`final_emotion`، `text_emotion`، `text emotion`. لديك خياران عمليان:

1. **صيغة المُقيِّمَين** (ما استُخدم في هذا المشروع): أعمدة تطابق الأنماط
   المُهيَّأة أعلى `1_data_aggregation.py` — `RATER_1_PATTERN`،
   `RATER_2_PATTERN` — مع عمود `judge` اختياري لحالات اختلاف المُقيِّمَين.
   أعِد تسمية أعمدة المُقيِّمين لديك لتطابق هذه الأنماط، أو عدّل الأنماط
   لتطابق أسماء أعمدتك.
2. **الصيغة الموسومة مسبقًا** (أبسط، تسمية واحدة لكل صف): عمود باسم
   `final_emotion` (أو يحتوي على `text_emotion` / `text emotion`) بتسمية
   واحدة محسومة لكل صف. هذا يتخطى منطق اتفاق المُقيِّمين تمامًا، وهو أسهل
   طريقة لاستيراد بياناتك الخاصة إذا لم يكن لديك عدة مُقيِّمين.

يجب أن تكون كل قيمة توسيم إحدى المشاعر الثمانية الصالحة (أو صيغة معروفة/خطأ
إملائي شائع — راجع `LABEL_MAP` في السكربت):

```
sadness (حزن) · joy (فرح) · anger (غضب) · surprise (دهشة) · anxiety (قلق) · fear (خوف) · disgust (اشمئزاز) · neutral (حياد)
```

---

## 3. Step-by-step pipeline | خطوات خط الأنابيب

**[English]**

```bash
# 0. Create the folder and drop your labeled .xlsx files in it
mkdir -p raw_annotations
# copy your files into raw_annotations/ now

# 1. Aggregate + clean + split
python src/1_data_aggregation.py
```

**What to check in the output of step 1:**
- `All N files are valid — ready to process` — if this errors out instead,
  it prints exactly which file is missing `text` or an emotion column, and
  what columns it *did* find, so you can fix the file directly.
- **Label source breakdown** — how many rows were resolved by rater
  agreement vs. arbitration vs. single-rater vs. machine fallback. A very
  high share of "machine fallback" means most of your data has no real
  human label — treat that model with proportionally less confidence.
- **Cohen's Kappa** (only computed where both raters labeled the same row).
  Below ~0.4 is weak agreement — it suggests your label taxonomy or
  annotator instructions need clarification before the resulting model is
  trustworthy. 0.6+ is good.
- **Emotion distribution** — if any class has fewer than ~10 samples,
  expect a near-zero F1 score for that class specifically (this is exactly
  what happened with `disgust`/`neutral` in this project's own results —
  see [Model Training & Results](../README.md#-model-training--results--تدريب-النموذج-والنتائج)
  and [Honest Limitations](../README.md#-honest-limitations--محدوديات-صادقة)).
- Output files: `Master_Dataset_Final.xlsx`, `train.csv`, `val.csv`, `test.csv`
  (all `.gitignore`d — they contain your raw text and stay local/private).

```bash
# 2. Train (pick one — weighted is recommended for imbalanced classes)
python src/2_train_model.py --mode normal
python src/2_train_model.py --mode weighted

# 3. Evaluate
python src/3_evaluate_model.py --model ./arabert_emotion_weighted_final --tag weighted
python src/3_evaluate_model.py --compare-baselines
```

**What to check in steps 2–3:**
- Training prints per-epoch loss — watch for validation loss increasing
  while training loss keeps dropping (overfitting); with a small dataset
  this is common and fewer epochs may generalize better.
- `--mode weighted` computes per-class weights inversely proportional to
  class frequency (via `WeightedTrainer`) — use this if your emotion
  distribution is imbalanced, which it almost certainly will be.
- Evaluation prints a full per-class precision/recall/F1 table plus overall
  accuracy and macro-F1. Compare macro-F1 (not accuracy) across runs — with
  imbalanced classes, accuracy alone can look good while minority classes
  are never predicted correctly.
- `--compare-baselines` runs classical sklearn baselines (e.g. TF-IDF +
  logistic regression) on the same split so you can sanity-check whether
  the fine-tuned transformer is actually earning its complexity.

**[العربية]**

```bash
# ٠. أنشئ المجلد وضع ملفات .xlsx الموسومة بداخله
mkdir -p raw_annotations
# انسخ ملفاتك إلى raw_annotations/ الآن

# ١. التجميع + التنظيف + التقسيم
python src/1_data_aggregation.py
```

**ما يجب مراجعته في مخرجات الخطوة الأولى:**
- **توزيع مصدر التوسيم** — نسبة الصفوف المحسومة باتفاق المُقيِّمَين مقابل
  التحكيم مقابل مُقيِّم واحد مقابل البديل الآلي. نسبة عالية جدًا من "البديل
  الآلي" تعني أن معظم بياناتك بلا تسمية بشرية حقيقية.
- **قيمة Cohen's Kappa** — أقل من ٠.٤ يعني اتفاقًا ضعيفًا، ما يستدعي توضيح
  تصنيف المشاعر أو تعليمات المُقيِّمين. ٠.٦ فأعلى يُعد جيدًا.
- **توزيع المشاعر** — أي فئة بأقل من ١٠ عينات تقريبًا يُتوقع أن تحصل على
  درجة F1 شبه صفرية خاصة بها.
- ملفات المخرجات: `Master_Dataset_Final.xlsx`، `train.csv`، `val.csv`،
  `test.csv` (كلها مستثناة عبر `.gitignore` — تبقى محلية وخاصة).

```bash
# ٢. التدريب (اختر واحدًا — الموزون مُوصى به للفئات غير المتوازنة)
python src/2_train_model.py --mode normal
python src/2_train_model.py --mode weighted

# ٣. التقييم
python src/3_evaluate_model.py --model ./arabert_emotion_weighted_final --tag weighted
python src/3_evaluate_model.py --compare-baselines
```

---

## 4. Using your newly trained model in the full pipeline | استخدام نموذجك المُدرَّب حديثًا في خط الأنابيب الكامل

**[English]**
By default, `src/4_emotion_analysis_system.py` loads the published Hugging
Face model via these two constants near the top of the file:

```python
TEXT_MODEL = "engdarwish/Arabic_Multimodal_Emotion_Detection"
TEXT_MODEL_SUBFOLDER = "Training_Results/model"
```

To use your own locally-trained model instead, point `TEXT_MODEL` at your
local output directory (e.g. `"./arabert_emotion_weighted_final"`) and set
`TEXT_MODEL_SUBFOLDER = None`. Everything downstream (segmentation, fusion
with the visual model, hate-speech filtering, output generation) works
unchanged.

**[العربية]**
افتراضيًا، يحمّل `src/4_emotion_analysis_system.py` النموذج المنشور على
Hugging Face عبر هذين الثابتين أعلى الملف: `TEXT_MODEL` و
`TEXT_MODEL_SUBFOLDER`. لاستخدام نموذجك المُدرَّب محليًا بدلاً منه، وجّه
`TEXT_MODEL` إلى مجلد المخرجات المحلي لديك (مثل
`"./arabert_emotion_weighted_final"`) واجعل `TEXT_MODEL_SUBFOLDER = None`.
كل ما بعد ذلك (التقطيع، الدمج مع النموذج البصري، تصفية خطاب الكراهية،
توليد المخرجات) يعمل دون تغيير.

---

## 5. Troubleshooting | استكشاف الأخطاء وإصلاحها

**[English]**

| Problem | Likely cause / fix |
|---|---|
| Script exits immediately with a message about `raw_annotations/` | The folder is missing or empty — create it and add your labeled `.xlsx` files (see section 2). |
| `ValueError: N invalid file(s)` | One or more files are missing a `text` column or a recognizable emotion column — the printed report shows exactly which columns each file has; rename or add the missing one. |
| Cohen's Kappa prints as `nan` | No rows had labels from *both* raters on the same row — expected if you're only using the pre-labeled single-column format; this isn't an error. |
| One class has ~0 precision/recall after training | That class had too few training examples — collect more samples for it, or accept the limitation and document it (as this project does). |
| Training is extremely slow | You're on CPU — fine-tuning a transformer needs a GPU to be practical; inference (Option 1 in the README) works fine on CPU. |

**[العربية]**

| المشكلة | السبب المحتمل / الحل |
|---|---|
| السكربت يتوقف فورًا برسالة عن `raw_annotations/` | المجلد مفقود أو فارغ — أنشئه وأضف ملفات `.xlsx` الموسومة (راجع القسم الثاني). |
| `ValueError: N invalid file(s)` | ملف أو أكثر ينقصه عمود `text` أو عمود توسيم يمكن التعرف عليه — التقرير المطبوع يوضح أعمدة كل ملف بالضبط. |
| Cohen's Kappa تظهر كـ `nan` | لا توجد صفوف وسمها المُقيِّمان كلاهما — متوقع إذا كنت تستخدم الصيغة الموسومة مسبقًا فقط، وليس خطأً. |
| فئة واحدة بدقة/استدعاء شبه صفري بعد التدريب | عدد عينات تلك الفئة قليل جدًا — اجمع المزيد، أو اقبل المحدودية ووثّقها. |
| التدريب بطيء جدًا | تعمل على المعالج المركزي CPU — تدريب المحولات (transformer) يحتاج GPU ليكون عمليًا؛ الاستدلال فقط (الخيار الأول في README) يعمل جيدًا على CPU. |
