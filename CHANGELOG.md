# 0.2.0

- **Added** an offline [sensor exercise](docs/en/experience-order.md) with one CPU GRU, separate linear probes, three controls, measurements across time and an optional immediate state edit. Added bilingual examples and checks for scores, decisions, imports and distributions.
- **Fixed** input handling in the interactive exercise. An invalid entry repeats only its prompt. `q` and end of input exit cleanly. The JSON report includes units in `design.units`. The two readers, their commands and numerical references retain v0.1.0 behavior.
- **Compatibility.** The core modules passed all 64 tests in earlier hosted checks on Ubuntu 24.04 (ARM64 and x86_64) and macOS 15 (ARM64). On macOS 15 the launcher was required. Direct execution passed 63 of 64. No independent affected Linux host demonstrated the SME fix. [Test details](tests/README.md)

- **الإضافات** تشمل [تمرين المستشعر](docs/ar/experience-order.md) بمتحكم GRU واحد على CPU وفواحص خطية منفصلة وثلاثة ضوابط وقياس عبر الزمن وتدخل لحظي اختياري، وأمثلة باللغتين وفحوصًا للدرجات والقرارات والاستيراد والحزم.
- **الإصلاحات** تخصّ الإدخال التفاعلي في التمرين. يعيد البرنامج طلب الحقل الخاطئ وحده ويخرج عند `q` أو نهاية الإدخال. تظهر وحدات القياس في `design.units` في JSON. بقي سلوك القارئَين وأوامرهما والمراجع العددية كما في 0.1.0.
- **التوافق.** اجتازت الوحدات الأساسية الاختبارات الـ64 في فحوص مستضافة سابقة على Ubuntu 24.04 بمعماريتَي ARM64 وx86_64 وعلى macOS 15 بمعمارية ARM64. احتاج macOS 15 إلى المشغّل، ونجح التشغيل المباشر في 63 من 64. لم نثبت زوال عطل SME على جهاز Linux مستقل متأثر. [تفاصيل الفحوص](tests/README.ar.md)

- Linux ARM64 uses the pinned 2.16.0+cpu wheel. Linux x86_64 and macOS arm64 keep the 2.15.0 series. No model or tolerance changes.
- تغيّرت عجلة Linux ARM64 وحده إلى 2.16.0+cpu. بقي Linux x86_64 وmacOS arm64 على 2.15.0. لم يتغير النموذج أو حد المطابقة.

- Restored the H reduction order on Linux ARM64 and added a scoped, ordered CPU launcher for macOS 15. Frozen comparisons are unchanged.
- استُعيد ترتيب التطبيع في H على Linux ARM64 وأُضيف مشغّل حساب محدود النطاق على macOS 15. بقيت المقارنات المجمدة ثابتة.

- The educational ridge probes use reduced QR on a centered design with extra penalty rows. The intercept remains unpenalized and the slope penalty remains 0.05. Historical comparisons are preserved.
- تستخدم فواحص التمرين التعليمي تحليل QR المصغّر بعد توسيط المدخلات وإضافة صفوف العقوبة. بقي الثابت دون عقوبة وبقيت عقوبة الميول 0.05. حُفظت المقارنات التاريخية.

# 0.1.0 · FURHUD AI | فُرْهُد

- Two CPU readers, eleven variants, training, numerical checkpoints, inference and independent scoring.
- New synthetic ship, travel and English format examples. Paired-rate and sensitivity calculations.
- Hash-pinned dependencies, tests, bilingual documentation and [historical mapping](docs/en/lineage.md).
- Historical weights, test banks and private data excluded.

يضم الإصدار محرّكين للتدريب والاستدلال والتقييم، وأمثلة مصطنعة جديدة، وحسابًا مستقلًا لفروق المعدّل وحد الحساسية. يحفظ [سجل التسمية](docs/ar/lineage.md) صلة الشيفرة بأصلها. تبقى الأوزان والاختبارات التاريخية والبيانات الخاصة خارج الإصدار.
