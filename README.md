# Final Ermakova security analytics and prognostics lab

## Запуск демонстрации

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt
python3 demo.py
```

Демонстрация использует только синтетические данные. Она создаёт случайные деревья выражений, применяет генетические операторы и подбирает параметры формулы `a·sin(p·x)+b`.

Дополнительные аргументы:

```bash
python3 demo.py --seed 42 --count 6
```

## Тесты

При активированном `.venv`:

```bash
python3 -m unittest discover -s tests
```
