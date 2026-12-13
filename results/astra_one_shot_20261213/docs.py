from pathlib import Path

# Different subjects from the calibration articles. One prompt per fresh context.
held = {
    "en": "A light breeze crossed the bay. Two fishing boats had already left the harbour when the tide began to turn. As the sun rose behind a bank of clouds, a child on the pier pointed to a small red sail just beyond the breakwater.",
    "ru": "На рассвете по узкой тропинке к озеру вышла группа туристов. Они искали место, где можно было бы поставить палатки и приготовить завтрак. К полудню ветер стих, и на поверхности воды отразились вершины сосен.",
    "pl": "Pociąg do Gdańska zatrzymał się na małej stacji. Starsza pani wysiadła z ciężką walizką, a konduktor pomógł jej zejść na peron. Od strony lasu dochodził cichy szum drzew i śpiew ptaków.",
    "math": "A bag holds three green and four blue marbles. Two are drawn without replacement. The probability of two green draws is three sevenths times two sixths, or one seventh. If the first marble is replaced, the second draw becomes independent.",
    "code": "def bisect_left(values, target):\n    lo, hi = 0, len(values)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if values[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
    "rare_en": "The first woman to win the Fields Medal was Maryam Mirzakhani. She was born in Tehran and studied at Sharif University of Technology before earning her doctorate at Harvard under the supervision of Curtis McMullen.",
    "rare_pl": "Autorem powieści Solaris jest Stanisław Lem. Książka ukazała się po raz pierwszy w 1961 roku. Jej główny bohater, psycholog Kris Kelvin, przybywa na stację badawczą krążącą wokół planety Solaris.",
    "rare_ru": "Первым человеком, вышедшим в открытый космос, стал Алексей Архипович Леонов. Выход состоялся 18 марта 1965 года во время полёта космического корабля «Восход-2». Командиром корабля был Павел Беляев.",
}
source = Path(__file__).resolve().parents[2]/'runtime/boom_final/eval/mixed_activation_calib_large.txt'
lines = source.read_text().splitlines()
train = {f"train_{i}": lines[i] for i in (1, 2, 7, 9, 10, 11, 17, 18, 19, 20, 21, 23, 25, 26, 27, 31, 32, 36, 40, 41, 42, 43, 44, 51, 53, 57, 58, 61)}
for path, docs in [('all.tsv', {**held, **train}), ('held.tsv', held)]:
    Path(path).write_text(''.join(k+'\t'+v.replace('\n', ' ').replace('\t', ' ')+'\n' for k,v in docs.items()))
