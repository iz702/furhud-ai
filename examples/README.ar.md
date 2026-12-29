[English](README.md) · [الرئيسة](../README.ar.md) · [الدليل](../docs/ar/guide.md)

# غيّر القصة وتتبّع الإجابة

استخدم البيئة المفعّلة في جذر المشروع. قارن [مدخل بخيارين (2)](structure.jsonl) و[حل المثال](structure-gold.jsonl) مع [مدخل 3 خيارات](ii.jsonl) و[حل المثال](ii-gold.jsonl). يحتوي كل مدخل على قصتين (2)، لكل منهما سؤال مباشر وآخر مركّب. تخصّ هذه الحلول المثال وحده. راجع مادتي التدريب الجديدتين [للبنية](structure-train.jsonl) و[لفُرْهُد الثاني](ii-train.jsonl).

تدرّب الأوامر النموذج، ثم تكتب الدرجات وتعيد التصحيح من دون استدعاء القارئ. استخدم أسماء مخرجات جديدة عند التكرار.

```sh
mkdir -p runs
python -I -m furhud_ai.cpu furhud_ai train structure A runs/a.npz examples/structure-train.jsonl
python -I -m furhud_ai.cpu furhud_ai predict structure A runs/a.npz examples/structure.jsonl runs/a.jsonl
python -I -m furhud_ai.cpu furhud_ai score structure A examples/structure.jsonl runs/a.jsonl examples/structure-gold.jsonl
python -I -m furhud_ai.cpu furhud_ai train ii AS runs/as.npz examples/ii-train.jsonl
python -I -m furhud_ai.cpu furhud_ai predict ii AS runs/as.npz examples/ii.jsonl runs/as.jsonl
python -I -m furhud_ai.cpu furhud_ai score ii AS examples/ii.jsonl runs/as.jsonl examples/ii-gold.jsonl
```

يظهر سطرا التصحيح بالصيغة الآتية.

```text
{"correct": 3, "questions": 4, "ties": 0}
{"correct": 2, "questions": 4, "ties": 0}
```

### تثبيت معدل التعلّم

في تجربة البنية يستخدم A افتراضيًا 0.002 ويستخدم G معدل 0.0007. ثبّت معدل 0.0007 في النموذجين مع البذرة والبيانات نفسيهما. يحفظ الأمران الأوزان في ملفين مستقلين ويطبعان المعدل الفعلي وبصمة حالة النموذج. استخدم مدخلات العرض نفسها لتجربة التنبؤ والتصحيح.

```sh
for model in A G; do
  python -I -m furhud_ai.cpu furhud_ai train structure "$model" "runs/$model-fixed.npz" examples/structure-train.jsonl --learning-rate 0.0007 --seed 17
  python -I -m furhud_ai.cpu furhud_ai predict structure "$model" "runs/$model-fixed.npz" examples/structure.jsonl "runs/$model-fixed.jsonl"
  python -I -m furhud_ai.cpu furhud_ai score structure "$model" examples/structure.jsonl "runs/$model-fixed.jsonl" examples/structure-gold.jsonl
done
```

تمثّل هذه الجولة مثالًا تعليميًا ببذرة واحدة. البذرة نفسها لا تضمن تساوي جميع الموترات الابتدائية. لا تكفي هذه المقارنة لترتيب البنيتين. في تجربة أوسع كرّر المقارنة عند كل معدل، وحدّد البذور ومعيار التقييم سلفًا واحتفظ بكل الجولات.

### كتابة مثال جديد

ضع كائن JSON واحدًا في كل سطر بترميز UTF-8. يتطلب التنبؤ حقول `id` و`context` و`question` و`choices` فقط. المعرّف سلسلة نصية فريدة. يجب أن يكون كل خيار كلمة واحدة تظهر في القصة وتختلف عن بقية الخيارات بعد حذف العلامات. اختم الجمل بنقطة. الحد الأقصى 64 جملة و128 كلمة للجملة أو السؤال و96 موضعًا مرمّزًا للكلمة.

أضف للتدريب `gold` مطابقًا لنص أحد الخيارات. قدّم للتصحيح ملفًا مستقلًا فيه `id` و`gold`. لعدّ العائلات المكتملة أضف `family` لكل مرجع وقدّم مجموعة التصحيح كاملة، أي 48 سؤالًا للبنية أو 10 أسئلة مركّبة لفُرْهُد الثاني. يتحقق المصحح من حجم المجموعة، ويتحقق الباحث من نوع الأسئلة وانتمائها للعائلات. تربط بصمة SHA-256 كل تنبؤ بمدخله الدقيق وفرعه ونموذجه وحالة أوزانه. يرفض المصحح خلط الأوزان. للتحقق المستقل مرّر إلى `score` الخيار `--state-sha256` مع قيمة `state_sha256` التي طبعها `train`. عند إغفال الخيار يُؤخذ معرّف الأوزان من ملف التنبؤ نفسه. تكشف هذه الفحوص الخلط العرضي، ولا توفر توقيعًا رقميًا. تتضمن المخرجات الخيارات بترتيبها والدرجات الخام `scores` والاسم المتوقع. لا تخلط المهام أو تعدّل الدرجات المحفوظة.

جرّب تغيير المرسلة في نسخة مستقلة. حدّث المرجع قبل التنبؤ بمعزل عن النموذج. يكتسب تغيّر الإجابة معناه عندما تغيّر القصة بالفعل من تؤدي الدور.

تخلو القصص الافتراضية من التشكيل. راجع [المدخلات المتاحة قبل التدريب](../docs/ar/lineage.md) قبل تفسير أثر التطابق اللفظي.

## تحقق من مخرجات ترتيب الخبرات في 0.2.0

من جذر المصدر، مرّر الناتج إلى [أداة الفحص](../scripts/check_order.py). تتحقق من الحساب عند عتبة الصفر، وتقبل خطأ تنبؤ الفاحص إذا وافق القرار الدرجة.

```sh
python -I -m furhud_ai.experience_order --seed 211 --json | python -I scripts/check_order.py
```

اقرأ `example.stories["XY-AC"]`. قارن `choice` مع `first` و`head_choice` مع `second`. في كل خلية من `readouts` يعرض `quartets.attempts` عدد المحاولات وهو 24 مقابل 8 في كل خلية من `controls`. للتفاصيل راجع [دليل القياس](../docs/ar/experience-order.md).
