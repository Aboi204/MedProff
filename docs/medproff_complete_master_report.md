# التقرير المرجعي الشامل لمشروع MedProff (الفكرة، الهدف، الخطة، وكل ما تم إنجازه وتعديله)

> **تاريخ التحديث:** 2026-12-11  
> **المستودع الرسمي (GitHub Public):** https://github.com/Aboi204/MedProff  
> **حالة الاختبارات الآلية:** `17 / 17` اختبار ناجح (`pytest tests/ -v`)  
> **التكلفة الإجمالية للمشروع:** `$0` (مجاني بالكامل 100%)

---

## 1. الفكرة والهدف (Vision & Core Goal)

### ما هي فكرة MedProff؟
**MedProff** هو استوديو تعليمي طبي محلي (`Local-First`) يحوّل **أي ملف PDF لمحاضرة طبية في كافة مواد الطب** (باطنة، جراحة، فسيولوجي، باثولوجي، تشريح، ميكروبيولوجي، فارماكولوجي، تفكير إكلينيكي، وغيرها) — بما فيها الشرائح الكثيفة والمخططات والجداول البصرية — إلى **محاضرة صوتية عربية متعمقة ومنطقية** تُشرح بالمنهجية الاستنباطية الهادئة لأستاذ الجامعة المصري **أ.د. عبد المتعال فودة** (والتي يجري حالياً توسيعها إلى نظام **عقل تخصصي من طبقتين `2-Layer Specialty Brain`**).

### ما المشكلة التي يحلها المشروع؟
- **ملخصات الـ AI التقليدية** تختصر المحاضرة في نقاط مرقمة جافة (`0.4x–1.2x`) وتقرأ الشرائح بترتيبها المبعثر دون بناء الفهم السببي.
- **قارئات الصوت التقليدية (`TTS`)** تقرأ النص حرفياً بنبرة آلية مملة وتتعثر في المصطلحات الإنجليزية والرموز والوحدات الطبية.
- **MedProff** يبني **«قصة سببية متصلة»** من المبادئ الأولى (`First-Principles`) بحيث يستنتج الطالب الآلية والأعراض والتشخيص والتدبير بصفر حفظ صم، ثم يولّد صوتاً طبيعياً متماسكاً جاهزاً للاستماع الفوري والتنزيل (`MP3` + `Markdown`).

---

## 2. المبادئ والقيود الحاكمة غير القابلة للكسر (`GEMINI.md` & `PRODUCT.md`)

| القاعدة | التفاصيل الإلزامية |
| :--- | :--- |
| **1. مجانية المشروع بالكامل (`$0`)** | صفر APIs مدفوعة، صفر استضافة مدفوعة. التشغيل يعتمد على مفاتيح Google AI Studio المجانية (مع تدوير تلقائي لعدة مفاتيح)، Google Colab T4 المجاني للتفريغ الصوتي، و`ffmpeg` محلياً. |
| **2. تعميم على كل مواد الطب** | المحرك لا يقحم أدوية أو فارماكولوجي في محاضرات التشريح أو الفسيولوجي أو التفكير النقدي؛ يلتزم تماماً بموضوع الـ PDF المرفوع. |
| **3. نقاء الأسلوب الأكاديمي** | **حظر تام** للزمات الشخصية السوقية أو المتكلفة، و**حظر تام** لمسرحية «الامتحان الشفوي والممتحن». النبرة: عامية مصرية أكاديمية هادئة ومهذبة + مصطلحات طبية إنجليزية بحروفها اللاتينية القياسية. |
| **4. قدسية النص المنطوق (`>= 0.90`)** | أثناء استخلاص المنهجية من محاضرات الأساتذة، يُمنع تفصيح أو إعادة صياغة كلام الأستاذ؛ الترميم يقتصر على تصحيح المصطلحات الإنجليزية وإزالة ضوضاء ASR فقط. |
| **5. عزل العينة المحجوبة (`Holdout`)** | محاضرة الاختبار `H8rE8wl2Ybw` (`Alpha Blockers`) معزولة تماماً في `data/holdout/` وممنوع دخولها أي خط استخلاص أو تدريب لضمان نزاهة التقييم. |

---

## 3. المعمارية التقنية الكاملة (System Architecture)

يتكون المشروع من خطَّي عمل متكاملين: **خط استخلاص العقل التربوي (Offline)** و**خط الاستوديو التوليدي (Online Local-First)**:

```mermaid
flowchart LR
    subgraph OFFLINE["1. خط استخلاص العقل التربوي (Offline Factory)"]
        YT["محاضرات YouTube + الكتاب المرجعي<br/>(10 فصول / 24 محاضرة)"] --> COLAB["Google Colab Free T4<br/>(faster-whisper large-v3-turbo)"]
        COLAB --> RESTORE["ترميم المصطلحات الإنجليزية<br/>(حفظ حرفي >= 90%)"]
        RESTORE --> FIVE["تحليل خماسي المحاور<br/>(Antigravity Workflows)"]
        FIVE --> BANK["العقل التربوي v3.0<br/>Constitution v3.0 + 7 Archetypes / 27 Subpatterns"]
    end

    subgraph STUDIO["2. استوديو MedProff المحلي (Local-First App)"]
        PDF["ملف PDF طبي + مخططات"] --> PARSER["pdf_parser.py<br/>(rawdict + Gemini Vision)"]
        PARSER --> PLANNER["lecture_engine.py — Macro Planner<br/>(Asymmetric Budget + Cognitive Blueprint)"]
        BANK --> PLANNER
        BANK --> GEN["lecture_engine.py — Segment Generator<br/>(6-Step CoP + Rolling Concept Ledger)"]
        PLANNER --> GEN
        GEN --> TTS["tts_engine.py<br/>(Gemini Native TTS + ffmpeg loudnorm -16 LUFS)"]
        TTS --> UI["app/studio.py (Material 3 / NotebookLM UI)<br/>تشغيل فوري + تنزيل MP3 & MD"]
    end
```

---

## 4. كل ما تم إنجازه مرحلةً بمرحلة (Complete Chronological Log)

### المرحلة 0: التجربة الاسترشادية والاختبار الأعمى الثلاثي (`Ch02 Autonomic`)
- تم اختيار **6 محاضرات** من فصل `Autonomic Pharmacology` مع عزل محاضرة `Alpha Blockers` (`H8rE8wl2Ybw`) كعينة اختبار عمياء في `data/holdout/`.
- تفريغ الصوت على Google Colab T4 عبر `faster-whisper large-v3-turbo` وربطه بفقرات كتاب المنصورة.
- إجراء **اختبار أعمى ثلاثي** ([holdout_report.md](file:///c:/Users/ISLAM/Desktop/MedProff/data/pilot_ch02/eval/holdout_report.md)) لمقارنة 3 مناهج:
  - **`Gemini + Pedagogy Constitution + Exemplars`:** **`4.4 / 5`** (الفائز الكاسح).
  - **`Generic Baseline`:** **`2.8 / 5`**.
  - **`Qwen2.5-7B QLoRA (SFT + DPO)`:** **`1.2 / 5`** (تكرار وهلاوس وتدهور لغوي).
- **القرار الهندسي الحاسم:** إلغاء تدريب أوزان `7B QLoRA/DPO` تماماً، وتوجيه كل الجهد نحو **هندسة الدستور المعرفي وبنك القوالب الموجه سياقياً** فوق نماذج Gemini الكاملة.

### المرحلة 1: بناء وترقية محرك الاستوديو الأساسي (`Core Studio v1`)
- **[pdf_parser.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/studio/pdf_parser.py):**
  - إصلاح تداخل الأعمدة عبر `PyMuPDF rawdict` وتجميع السطور بالإحداثي الرأسي `y`.
  - كاشف ذكي للصفحات البصرية (`detect_visual_pages`) يتجاهل شعارات الجامعة/الشرائح المتكررة، ويرسل المخططات الحقيقية فقط إلى `Gemini Vision` (`enrich_pdf_visuals_with_vision`).
- **[lecture_engine.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/studio/lecture_engine.py):**
  - رفع ميزانية المخطط الكلي إلى `120,000` حرف مع سحب النص الكامل لكل مقطع من صفحاته الفعلية (`_gather_pages_excerpt`).
  - بناء **الذاكرة التراكمية (`Rolling Concept Ledger`)** لمنع تكرار المفاهيم أو التشبيهات أو نسخ آخر جملة من المقطع السابق.
  - فرض كتابة المصطلحات الطبية بحروف لاتينية قياسية + حارس التنظيف والإكمال التلقائي (`sanitize_and_complete_lecture`) لحذف أي عبارة محظورة وإكمال الجمل المقطوعة.
  - ترتيب أولوية نماذج النص: `gemini-3-flash-preview` ← `gemini-flash-latest` ← `gemini-3.5-flash` (وإبقاء `Lite` ملاذاً أخيراً فقط).
- **[tts_engine.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/studio/tts_engine.py):**
  - عزل قاطع لوسوم `<pedagogical_thinking>` و`<segment_ledger>` حتى عند تداخل ذكر الوسم داخل التفكير (`_strip_thinking_and_isolate_lecture`).
  - تطبيع شامل للرموز والوحدات الطبية لكل التخصصات (`mmHg`, `g/dL`, `mEq/L`, `µg`, `±`, `%`, `°C`, `vs.`, `α/β`).
  - تقطيع صوتي آمن عند `1800` حرف مع تقسيم تلقائي إلى `950` حرف عند الوصول لسقف طول الصوت.
  - إزالة بادئة التعليمات العربية من `contents` لأن `gemini-3.8-flash-tts` كان يقرؤها بصوت عالٍ.
  - تدوير مفاتيح API ونماذج `Gemini Native TTS` (`gemini-3.8-flash-tts` ← `gemini-3.1-flash-tts-preview` ← `gemini-2.5-flash-preview-tts`).
  - معالجة صوتية عبر `ffmpeg` (`highpass=f=65,loudnorm=I=-16:TP=-1.5:LRA=11`) لتوحيد نبرة وشدة الصوت عبر كل المقاطع.
- **التحقق الحي:** اختبار كامل على ملف `Critical_Thinking.pdf` (`8` صفحات بصرية محللة، وتوليد صوت `seg_01.mp3` بمدة `290.9` ثانية بجودة `24000Hz`).

### المرحلة 2: الاستقراء متعدد الشباتر (`7` فصول / `11` محاضرة / `43` نافذة)
- تغطية 7 فصول طبية متباينة: `ch01_general`، `ch04_autacoids`، `ch05_cardio`، `ch07_respiratory`، `ch09_endocrine`، `ch10_cns`، `ch11_antimicrobial`.
- تفريغ `11/11` محاضرة عبر [03_Colab_Phase2_MultiChapter_ASR.ipynb](file:///c:/Users/ISLAM/Desktop/MedProff/notebooks/03_Colab_Phase2_MultiChapter_ASR.ipynb) ومزامنة Drive عبر [phase2_drive_sync.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/prep/phase2_drive_sync.py).
- ترميم `43/43` نافذة (أدنى نسبة تطابق حرفي `0.9359`، صفر فشل) وتحليلها خماسياً عبر [build_phase2_archetype_bank.py](file:///c:/Users/ISLAM/Desktop/MedProff/workflows/build_phase2_archetype_bank.py).
- إضافة **التوجيه السياقي للقوالب الفرعية** (`_score_subpattern` + `select_archetype_exemplars`) داخل `lecture_engine.py`.

### المرحلة 3: استكمال ما تبقى من شباتر أ.د. فودة (`Ch03`, `Ch06`, `Ch08` / `8` محاضرات / `31` نافذة)
- تغطية الفصول المتبقية (`Ch03 Diuretics`، `Ch06 Blood`، `Ch08 GIT`) عبر [phase3_fouda_remaining_setup.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/prep/phase3_fouda_remaining_setup.py) و[04_Colab_Phase3_Fouda_Remaining_ASR.ipynb](file:///c:/Users/ISLAM/Desktop/MedProff/notebooks/04_Colab_Phase3_Fouda_Remaining_ASR.ipynb).
- ترميم `31/31` نافذة (`fallbacks=0`، كلها `>= 0.90`) ودمجها في [archetype_exemplars.json](file:///c:/Users/ISLAM/Desktop/MedProff/data/pedagogy/archetype_exemplars.json) ليصل البنك إلى **7 أنماط كبرى / 27 قالباً فرعياً موثقاً** بدليل إيقاع (`pacing_guide`).

### المرحلة 4: التحليل العميق لعقلية أ.د. فودة ودمج المحركات السبعة (`Engine v3.0`)
- تحليل إمبريقي شامل عبر **10 فصول (24 محاضرة / 112 وحدة تحويل)** في [fouda_cognitive_genius_analysis.md](file:///c:/Users/ISLAM/Desktop/MedProff/docs/fouda_cognitive_genius_analysis.md):
  - **البصمة الرقمية:** نسبة التوسع من `2.4x` إلى `17.5x` (الوسيط `4.5x`، المتوسط `5.07x`، وقمم `17.5x` في `Ch05 Cardio` و`13.0x` في `Ch11` و`12.5x` في `Ch06` و`12.0x` في `Ch09`).
  - استخلاص **المحركات المعرفية السبعة** (التوسع غير المتكافئ والفرز القاسي، هدم المغالطة وتجريد المصطلح، تحويل الرياضيات والجداول لفيزياء وحدس `1x vs 10x`، السّباكة التشريحية والهندسة المكانية، حل المفارقات والأسئلة العكسية، بوابات السلامة السريرية `Mimics / Unload Before Stimulate`، وحماية الذاكرة العاملة `Delayed Jargon Reveal / Prototype Compression`).
- **دمج فعلي داخل المحرك الحي (`v3.0`):**
  - ترقية [general_medical_constitution.md](file:///c:/Users/ISLAM/Desktop/MedProff/data/pedagogy/general_medical_constitution.md) إلى **الإصدار `v3.0`** بإضافة القسم الصفري للمحركات السبعة وتسلسل التنفيذ السداسي.
  - ترقية [lecture_engine.py](file:///c:/Users/ISLAM/Desktop/MedProff/src/studio/lecture_engine.py): إضافة `_clamp_asymmetric_target_words` (توزيع ميزانية كلمات غير متكافئة حسب `bottleneck_foundation` / `core_deduction` / `compressed_trivia`) و`_build_segment_cognitive_brief` (تمرير `misconception_to_destroy` و`generative_law` و`paradox_or_safety_gate` من المخطط إلى مولّد المقاطع)، وإلزام `<pedagogical_thinking>` بالتنفيذ السداسي.
  - إضافة اختبار `test_v3_cognitive_engines_and_asymmetric_helpers` في [test_studio.py](file:///c:/Users/ISLAM/Desktop/MedProff/tests/test_studio.py) — نجاح **`17 / 17`** اختبار.

### المرحلة 5: إعادة تصميم واجهة Studio بالكامل (`Material 3 / NotebookLM Workspace`)
- تثبيت نظام `impeccable` وتوثيق الهوية في [DESIGN.md](file:///c:/Users/ISLAM/Desktop/MedProff/DESIGN.md) و[PRODUCT.md](file:///c:/Users/ISLAM/Desktop/MedProff/PRODUCT.md) وتحديث [.streamlit/config.toml](file:///c:/Users/ISLAM/Desktop/MedProff/.streamlit/config.toml).
- إعادة هيكلة الواجهة في [app/studio.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/studio.py) إلى معمارية نظيفة متعددة الوحدات:
  - **طبقة الواجهة (`app/ui/`):** [theme.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/ui/theme.py) (ألوان Material 3 الفاتحة `#F0F4F9` / `#FFFFFF` / `#0B57D0`، خطوط `Noto Sans Arabic`، معالجة RTL/LTR للمصطلحات الإنجليزية)، [i18n.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/ui/i18n.py) (دعم ثنائي اللغة عربي RTL / إنجليزي LTR)، [jobs.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/ui/jobs.py) (إدارة مهام التوليد بالخلفية)، و[state.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/ui/state.py).
  - **طبقة الصفحات (`app/views/`):** [library.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/views/library.py) (بطاقات المحاضرات وحالة الصوت)، [new_lecture.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/views/new_lecture.py) (معالج من 3 خطوات `Source → File anatomy → Generate`)، [lecture.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/views/lecture.py) (مشغل الصوت الكامل، قائمة الفصول، المقاطع القابلة للاستكمال بدون مسح القديم)، و[settings.py](file:///c:/Users/ISLAM/Desktop/MedProff/app/views/settings.py).
  - **الالتزام الصارم:** شريط تنقل علوي بدون Sidebar مزدحم، صفر إيموجي (أيقونات Material فقط `:material/*:`).

---

## 5. سجل أبرز الأعطال والتعديلات الهندسية المحلولة

| المشكلة المرصودة | الحل الهندسي المطبّق |
| :--- | :--- |
| تسرّب `<pedagogical_thinking>` إلى الصوت عند ذكر اسم الوسم داخل التفكير | بناء `_strip_thinking_and_isolate_lecture` في `tts_engine.py` |
| توقف Gemini TTS (`cand.content = None`) عند مقاطع `>= 2700` حرف | تقليص الحد إلى `1800` حرف مع تقسيم تلقائي إلى `950` حرف وتخطي الأزواج المستنفدة |
| قراءة `gemini-3.8-flash-tts` لتعليمات النبرة العربية بصوت عالٍ | تمرير `contents=text_chunk` الصافي فقط دون بادئة تعليمات |
| تفاوت شدة الصوت ونبرته بين مقاطع المحاضرة الواحدة | تطبيق `ffmpeg highpass=f=65,loudnorm=I=-16:TP=-1.5:LRA=11` |
| تكرار المفاهيم أو نسخ آخر جملة بين المقاطع + تعريب حروف المصطلحات | بناء `Rolling Concept Ledger` + قاعدة الحروف اللاتينية القياسية |
| خطأ Regex (`ال?شفوي`) في منظّف العبارات المحظورة | تصحيحه إلى `(?:ال)?شفوي` وتغطيته باختبار آلي |
| تراجع جودة `QLoRA 7B` (`1.2/5`) ورداءة `gTTS` و`403` في `edge-tts` | التخلي عنها نهائياً لصالح `Gemini Flash + Constitution v3.0 + Gemini Native TTS` |
| توحيد عدد كلمات كل المقاطع رغم اختلاف أهميتها السببية | تطبيق التوسع غير المتكافئ (`_clamp_asymmetric_target_words`) في `v3.0` |
| تعثّر `yt-dlp` أو حدود `gdrive` (403 rateLimitExceeded) أثناء سحب المحاضرات | إضافة `--socket-timeout 15` وتحويل `.opus 16kHz` + `backoff` تلقائي في سكربتات Drive |

---

## 6. حالة Git والمستودع الحالية

- **النسخ المرفوعة على GitHub (`origin/main`):**
  - `305ca44`: النسخة الأولية الكاملة (`Phase 1 + Phase 2 + Handoff` — `372` ملفاً).
- **النسخ المحفوظة محلياً (لم تُرفع بعد لـ `origin/main`):**
  - `e6662db`: نسخة `Phase 3` (شباتر `Ch03, Ch06, Ch08` وبنك الأنماط المحدّث).
- **تعديلات محلية جديدة جاهزة للـ Commit والرفع:**
  - المحرك المعرفي `v3.0` (`general_medical_constitution.md`, `lecture_engine.py`, `test_studio.py`) + تقرير تحليل العبقرية (`docs/fouda_cognitive_genius_analysis.md`) + تحديث `TODO.md`.
  - إعادة تصميم واجهة Studio الكاملة (`DESIGN.md`, `PRODUCT.md`, `.streamlit/config.toml`, `app/studio.py`, `app/ui/*`, `app/views/*`, `.agent/`, `.impeccable/`).

---

## 7. الخطة القادمة (Roadmap & Next Steps)

1. **توثيق ورفع الإصدار الحالي (`v3.0 + NotebookLM UI`) على GitHub:**
   - تحديث `HANDOFF.md` و`README.md` ليعكسا المحرك `v3.0` والواجهة الجديدة، ثم عمل `git commit` و`git push origin main` لحفظ كل الشغل بأمان.
2. **بناء معمارية «العقل التخصصي من طبقتين» (`2-Layer Specialty Brain`):**
   - فصل `data/pedagogy/` إلى طبقة أم موحدة (`core_algorithm.md` — جاهزة فعلياً في `v3.0`) + طبقة تخصصات (`specialties/<subject>/`) مع قائمة اختيار التخصص داخل `new_lecture.py`.
   - **أول اختبار إثبات قفزة (`Proof of Jump`):** تخصص **Cardiology / Internal Medicine** عبر تفريغ وتحليل **2–3 محاضرات فقط** لأستاذ كارديو/باطنة تختاره، ثم إعادة اختبار محاضرة الكارديو ومقارنة الجودة قبل وبعد.
   - التوسع لاحقاً إلى `Surgery / Anatomy` و`Pathology` و`Microbiology`.
3. **ميزات الواجهة المؤجلة (بعد تثبيت جودة التخصصات):**
   - فهرس فصول متزامن مع أرقام الصفحات والأوقات (`Slide-Synced Chapters & Timestamps`).
   - مخطط سبورة بصرية (`Visual Causal Diagram / Mermaid`) مرافق لكل مقطع.
   - ميزة «اسأل الأستاذ فيما سمعته» (`Pause & Ask Q&A`) داخل صفحة المحاضرة.
