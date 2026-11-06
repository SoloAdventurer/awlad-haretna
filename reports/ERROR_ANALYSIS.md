# Error analysis

Test passages: 1,188 · errors: 26 (2.2%) · cases analysed below: 26


## Automatic categories

| category | count | share |
|---|---|---|
| ambiguous (authors nearly tied) | 12 | 46% |
| dialogue-heavy | 8 | 31% |
| other | 5 | 19% |
| confident error (topic/genre confound?) | 1 | 4% |

## Most frequent confusions (true → predicted)

| true author | predicted | count |
|---|---|---|
| taha_hussein | mahfouz | 11 |
| taha_hussein | hakim | 7 |
| mahfouz | hakim | 5 |
| mahfouz | taha_hussein | 3 |

## Error rate per test book

| author | book | passages | error rate |
|---|---|---|---|
| hakim | الحب العذري | 39 | 0% |
| hakim | الحمير | 130 | 0% |
| hakim | الصفقة | 131 | 0% |
| mahfouz | التنظيم السري | 178 | 2% |
| mahfouz | قلب الليل | 133 | 3% |
| taha_hussein | أوديب وثيسيوس | 200 | 5% |
| taha_hussein | بين بين | 177 | 1% |
| taha_hussein | تجديد ذكرى أبي العلاء | 200 | 4% |

## Examples (most confident errors first)

Excerpts are cut to 100 characters; the full text is in `error_analysis.csv` (git-ignored).

| id | true → pred | conf. | words | auto category | excerpt |
|---|---|---|---|---|---|
| mahfouz-010f67ec5d-00103 | mahfouz → taha_hussein | 0.76 | 144 | confident error (topic/genre confound?) | بفترة انتقال تتواجد فيها الغرائز والعقل معًا، فما يقول به العقل تعارضه الغرائز، وما يزال النصر مقررً |
| taha_hussein-13741b2392-00054 | taha_hussein → mahfouz | 0.67 | 141 | other | وأعانته بالأدلة والبراهين، فأصبح وإنَّه لذو وجهين مختلفين، يدافع بأحدهما عن الإسلام وأصوله أمام الدي |
| mahfouz-ee7614af66-00115 | mahfouz → hakim | 0.66 | 143 | dialogue-heavy | – لا أثر لهذا الخبر في الجرائد! فحدجني بنظرة ساخرة ولم ينبِسْ. وتخيلت الأرض سائلة بحشود من الفئران ل |
| taha_hussein-f71a71e753-00086 | taha_hussein → hakim | 0.65 | 147 | other | الفجر وهو يلقي أشعته على البرناس ٤ حين كنت أسعى في الندى نحو الإله ألتمس جوابه. كنتُ لا أملك شيئًا إ |
| mahfouz-010f67ec5d-00010 | mahfouz → hakim | 0.61 | 150 | dialogue-heavy | وعندما أحلِّله لا أجده شيئًا، وهذا ما يؤكد طبيعته الأسطورية، حسبك أن تعرف أن قطبَيه الأساسيين — أبي  |
| mahfouz-010f67ec5d-00065 | mahfouz → hakim | 0.60 | 148 | dialogue-heavy | – ولكن ما الجمال؟ .. المسألة نداء يصيب مفتاحًا كهربائيًّا. – ألم ترغب أيضًا في حرمان جدك من وريثه ال |
| mahfouz-ee7614af66-00022 | mahfouz → taha_hussein | 0.59 | 148 | other | مطالَبون إلى ذلك بحب الجميع بلا تفرقة؛ وفاءً بحق المنبع الذي منه نهلتم، ولو لم يبادلوا حبكم بحبٍّ مث |
| taha_hussein-f71a71e753-00095 | taha_hussein → hakim | 0.58 | 141 | other | خيانةً من الآلهة ملؤها الجبن! إنها لخيانة لا تُطَاق ... ألا أَزَالُ إلى الآن خاضعًا لها؟ هل تنبَّأ ا |
| mahfouz-ee7614af66-00151 | mahfouz → hakim | 0.58 | 146 | dialogue-heavy | فارتفع صوته وهو يقول: أنتِ امرأة عنيدة بلا قلب. فهتفت: أنت أناني لا يهمك إلا مزاجك. – لي عليكِ حق ال |
| taha_hussein-13741b2392-00053 | taha_hussein → mahfouz | 0.56 | 148 | other | سلطان الدِّين؛ فدفعها إلى ما أحبَّه وصرفها عمَّا كره، ونقَّى طبيعتها من كلِّ غيٍّ، وصفَّى مزاجها من  |
| taha_hussein-13741b2392-00194 | taha_hussein → mahfouz | 0.53 | 137 | ambiguous (authors nearly tied) | عامةً، فقال: وإنْ لحق الإسلام خطبٌ يغضه فما وجدت مثلًا له نفس واجد وقد مدح النبي صلى الله عليه وسلم  |
| taha_hussein-f71a71e753-00136 | taha_hussein → mahfouz | 0.52 | 136 | ambiguous (authors nearly tied) | لننتفع مُسرعين بهذه اللحظة القصيرة التي يخلو فيها كلانا إلى صاحبه! لست كما تظنُّ، ولستُ أُريد شخْصَك |
| taha_hussein-f71a71e753-00059 | taha_hussein → hakim | 0.52 | 145 | ambiguous (authors nearly tied) | كريون : أقل مما تحبك من غير شك. أوديب : قل لي أيضًا: ... ألم يولد لهما الولد؟ كريون : هذه قصة أخرى.  |
| taha_hussein-f71a71e753-00129 | taha_hussein → mahfouz | 0.52 | 149 | ambiguous (authors nearly tied) | ولما قدَّمت أريان الجائزة لآخر الفائزين، نَهَضَ مينوس مُؤذنًا بانتهاء الحفل، ودَعَاني وحيدًا للقائه، |
| taha_hussein-f71a71e753-00072 | taha_hussein → hakim | 0.51 | 144 | ambiguous (authors nearly tied) | أنتيجون : بكل قلبي وبكل عقلي؛ ولولا أَنِّي أَتَحَدَّثُ إليك لقلتُ بكل نفسي، ولكنك لا تؤمن بالنفس أيض |
| taha_hussein-f71a71e753-00085 | taha_hussein → hakim | 0.50 | 145 | ambiguous (authors nearly tied) | أوديب : تعلمت فجأةً كيف أتخذ من هذا الجهل قوة. تيرسياس : قد كنت أظن أنَّك طُلَعة شديد الرغبة دائمًا  |
| taha_hussein-ec475f5d6c-00108 | taha_hussein → hakim | 0.49 | 146 | ambiguous (authors nearly tied) | لست أدري أين قَرَأْتُ — بل لعلي أعلم أني قَرَأْتُ في فصلٍ طويل أراد به صاحبه تعريف مصر إلى أعضاء الم |
| taha_hussein-13741b2392-00080 | taha_hussein → mahfouz | 0.49 | 142 | dialogue-heavy | زرقاء اليمامة، فقالوا: ما تقولين يا زرقاء؟! قالت: سف وإهان وتمرٌ وألبانٌ خيرٌ من الهوان. قالوا: فما  |
| taha_hussein-f71a71e753-00124 | taha_hussein → mahfouz | 0.48 | 139 | ambiguous (authors nearly tied) | وقد أُقِيمَ هذا الحفل في مَلعب عظيم في شكل نصف دائرة ينفرج مما يلي البحر، وقد شهده جُمْهُورٌ ضَخْمٌ  |
| taha_hussein-f71a71e753-00125 | taha_hussein → mahfouz | 0.48 | 150 | ambiguous (authors nearly tied) | فبدت خصورهم غاية في الضآلة والنحول كأنها المرامل. وكانَ الرِّجال سُمْرًا قد اتخذوا في أَيْدِيهم وسَو |
| taha_hussein-13741b2392-00192 | taha_hussein → mahfouz | 0.47 | 147 | ambiguous (authors nearly tied) | وقيل يجيء دينٌ بعد هذا فأودى النَّاس بين غدٍ وأمس إذا قلت المحال رفعت صوتي وإنْ قلت اليقين أطلت همسي |
| mahfouz-ee7614af66-00164 | mahfouz → taha_hussein | 0.47 | 142 | ambiguous (authors nearly tied) | عزيزة جدًّا؛ ذكرى ذلك الرجل الذي صاحَبه يومًا مثل ظله. شد ما يستحق الرثاء بحكايته الغريبة! وخليق به  |
| taha_hussein-13741b2392-00046 | taha_hussein → mahfouz | 0.47 | 140 | dialogue-heavy | دمشق إلى سنان. وفي ذلك يقول أبو العلاء: أرى حلبًا حازها صالحٌ وجال سنانٌ على جِلِّقا وحسان في سَلَفَ |
| taha_hussein-f71a71e753-00140 | taha_hussein → mahfouz | 0.46 | 140 | dialogue-heavy | أي حديقة! ولأي قصر! يا لها جنة مشوقة قد تعلقت بانتظار شيء لا أدري ما هو ... تحت ضوء القمر. كان ذلك ف |
| mahfouz-010f67ec5d-00099 | mahfouz → hakim | 0.42 | 139 | ambiguous (authors nearly tied) | وتنحنح ثم قال: لقد عشقتُ العقل وقدَّستُه فأحببتُ تبعًا لذلك الحقيقة، العقل هو ما يعمل بالمنطق والملا |

## Manual review

Fill `manual_category` in `error_analysis.csv` for at least 20 rows, then summarise the categories and what they imply (more data? different features? label problems?) in the report.

Suggested manual categories (add your own):
- **topic / genre confusion** – the passage is about something typical of another author (e.g. politics, religion, rural life)
- **dialogue / colloquial** – mostly speech; style is flattened or dialect words appear
- **short or low-information** – too little text to carry style
- **shared register** – formal or archaic MSA that several authors use alike
- **narrative description** – generic scene-setting with no stylistic markers
- **book-specific** – the book's own vocabulary/characters pull toward another author
- **label or text noise** – editor's note, foreword, quotation from another writer, OCR/EPUB artefact
