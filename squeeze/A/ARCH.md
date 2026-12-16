# Qwen4-35B-A3B, текстовая калибровка

База для A/B/C — официальный post-trained [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), ревизия `c93e56b88723044caa5fb44d752795e41f7a0cc8`. ID экспертов и слоёв в статистике начинаются с 0. Результаты привязаны к этим весам, включая PLE.

Проверка на CPU VM из каталога squeeze/A:

```bash
rev=c93e56b88723044caa5fb44d752795e41f7a0cc8
for file in config.json README.md model.safetensors.index.json; do
  curl -fsSL "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$rev/$file" -o "/data/squeeze/A/model/$file"
done
cd /data/squeeze/A
cat model/config.json
sed -n '40,68p' model/README.md
head model/model.safetensors.index.json
env/bin/python -c 'from transformers.models.qwen4_moe import modeling_qwen4_moe as m; c=m.Qwen4MoeTextConfig.from_pretrained("model"); print(c.norm_topk_prob,c.layer_types,c.ple_layer_ids,c.dtype)'
```

| Поле | Значение по config, карточке модели и Transformers 5.27.1 |
|---|---|
| Класс | Qwen4MoeForConditionalGeneration, text_config.dtype bfloat16 |
| Ствол | 40 MoE-слоёв, ширина 2048, 4 residual-ветви с рангом 256, vocab 248320, untied LM head |
| MoE в каждом слое | 256 routed, softmax FP32, top-8 с нормировкой, 1 shared с sigmoid. Ширина обоих типов FFN 512, SiLU |
| Линейное внимание | 30 слоёв Gated DeltaNet, 16 QK и 32 V головы по 128, conv 4, состояние FP32 |
| Разреженное внимание | Каждый четвёртый слой (3,7,…,39), в JSON full_attention, в Transformers indexed_attention (QSA). Q/KV 16/2 по 256, индексатор 4/1 по 128, сжатие ×4, бюджет 2048 токенов |
| Контекст | 1 048 576 нативно по карточке и max_position_embeddings. RoPE default, theta 10 000 000, доля 0.25 (64), interleaved mRoPE [11,11,10] |
| PLE | На втором слое (индекс 1), би- и триграммы, база 10 000 000, 8 голов на порядок, 128 шардов таблицы, размерность строки 128 |
| Вне калибровки | Выходная голова, визуальный энкодер и дополнительный MTP-слой |

Карточка отдельно указывает 35B/3B active, 20B n-gram и 2B MTP. В индексе 113 646 523 896 байт тензоров суммарно. Для планирования B/C важна сама PLE. Даже при 1 бите на каждый из ~20 млрд параметров она потребовала бы ~2.33 GiB (20e9/8/2**30) до метаданных. Сохранение части routed-экспертов само по себе не гарантирует размещения всей модели в 4.3 GiB.
