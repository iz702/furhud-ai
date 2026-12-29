# Learning rates on Arabic travel stories · معدل التعلّم في قصص سفر عربية

After installation, run either command locally. Each trains all six models on CPU.

```sh
python -I -m furhud_ai.cpu furhud_ai.rates
python -I -m furhud_ai.cpu furhud_ai.rates --seed 0 --json
```

## What changes?

Each story pairs three travelers with three cargoes. Three more sentences assign
the travelers to cities. The question asks where the carrier of a given cargo
went. Each split uses two sets of travelers and all six assignments within
each set. That gives 12 stories and 36 questions per split. Names, cargoes
and cities differ across splits. The sentence template stays fixed. Each answer
position occurs equally often for each question. The generator derives the
answer from the route map. Prediction sees only the questions, stories, IDs
and choices.

The `ii` readers AS, AR and G each train twice, once at 0.0007 and once at
0.0020. Each run starts from the same tensor values, with fresh AdamW state
and the same batch schedule. A shared digest does not imply identical
computations. Two epochs with batches of 12 give six updates per run.
AdamW's decay coefficient stays at 0.01, so the decay per step also scales
with the learning rate. The final model is always evaluated. JSON includes
training loss by epoch and model state hashes at both evaluations.

## Reading the results

The default seed is 0. In one local run every model reached 36/36. We added
evaluation negative log likelihood (NLL) as a secondary diagnostic after seeing
that ceiling. It averages the negative natural log of the probability assigned
to the keyed choice. Smaller values can distinguish two runs that choose the
same answers. They do not establish calibration.

| Reader | Correct at start | Final correct at both rates | Initial NLL | Final NLL at 0.0007 | Final NLL at 0.0020 |
|---|---:|---:|---:|---:|---:|
| AS | 13/36 | 36/36 | 1.0736 | 0.3938 | 0.1341 |
| AR | 13/36 | 36/36 | 1.0735 | 0.3952 | 0.1364 |
| G | 14/36 | 36/36 | 1.0697 | 0.3511 | 0.1127 |

Change in percentage points uses raw accuracy. Ties count equal top scores.
Values can vary across environments. These questions share stories, and one
seed gives no estimate of between-seed variation. Repeated names and the fixed
template may suffice. This example cannot rank architectures or rates, establish
Arabic comprehension, or reproduce the historical study's binding margin.

## قراءة التجربة بالعربية

يشغّل كل أمر ستة مسارات تدريب صغيرة محليًا. في كل قصة يحمل ثلاثة مسافرين
سلعًا مختلفة، ويسافر كل منهم إلى مدينة. نذكر السلعة في السؤال ونطلب الوجهة.
نغيّر توزيع المدن على الأشخاص بكل الطرق الممكنة. تتبدل الأسماء والسلع والمدن
بين التدريب والتقييم، وتبقى صياغة الجمل ثابتة. في كل مجموعة ١٢ قصة و٣٦ سؤالًا.

نجرّب معدّلَي تعلّم مع كل قارئ ونثبّت الأوزان الابتدائية وترتيب الدفعات.
يتضمن كل مسار ستة تحديثات للأوزان. يعرض الجدول عدد الإجابات الصحيحة قبل
التدريب وبعده. بعد أن أصاب الجميع في الأسئلة كلها عند البذرة صفر، أضفنا مقياسًا
وصفيًا مساعدًا هو متوسط سالب لوغاريتم احتمال الإجابة المرجعية. تنخفض قيمته
حين يزداد الاحتمال الذي يمنحه النموذج للإجابة المرجعية، حتى لو لم يتغير اختياره.

تشترك الأسئلة في القصص، وقد يكفي تكرار الاسم وثبات القالب للوصول إلى الإجابة.
لا تسمح هذه التجربة ذات البداية الواحدة بتفضيل قارئ أو معدل تعلّم عمومًا،
ولا تثبت فهم العربية أو تعيد حساب هامش الربط في الدراسة الأصلية.

## Regression check · اختبار ثبات التنفيذ

After inspecting seeds 0, 1 and 2, we added a software check for lower second-epoch training loss and more correct evaluation choices than at initialization and than one third of the 36 items. Seed 1 reached 28, 29 and 34 correct at the low rate for AS, AR and G, and 34 each at the high rate. All six cells reached 36 with seed 2. These are engineering checks on one template, selected after observation. They do not measure statistical significance or set a criterion for the historical study.

بعد فحص البذور 0 و1 و2 أضفنا اختبارًا برمجيًا لانخفاض خسارة التدريب في الدورة الثانية وارتفاع عدد الإجابات الصحيحة عن البداية وعن ثلث الأسئلة. في البذرة 1 أصاب AS وAR وG على الترتيب 28 و29 و34 سؤالًا بالمعدل المنخفض، وأصاب الثلاثة 34 بالمعدل المرتفع. بلغت الخلايا الست 36 في البذرة 2. اختير الفحص بعد رؤية النتائج على قالب واحد، ولا يقيس دلالة إحصائية أو يغيّر معيار الدراسة التاريخية.
