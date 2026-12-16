# Ошибки поиска

Проверяем попадание товаров с меткой Exact из WANDS. Часть найденных товаров может отсутствовать в исходной разметке.

## comfortable accent chair

Запрос `254`. nDCG@10 = 0.168.

Первые три результата

1. 24 '' wide barrel chair (`wands/33627`)
2. driskill 51 '' wide polyester armchair (`wands/14273`)
3. woodham 30 '' wide tufted top grain leather lounge chair (`wands/1255`)

Точные соответствия вне топ-10

- dwon 32.7 '' wide polyester armchair (`wands/10022`) — оказался за пределами кандидатов и BM25, и dense IVF.

## patio design

Запрос `443`. nDCG@10 = 0.247.

Первые три результата

1. lounger patio chair (`wands/23588`)
2. thuy patio chair (`wands/17936`)
3. purington circular patio sectional with cushions (`wands/4389`)

Точные соответствия вне топ-10

- sela folding stacking patio dining armchair (`wands/10043`) — оказался за пределами кандидатов и BM25, и dense IVF.

## queen wingback chair

Запрос `143`. nDCG@10 = 0.478.

Первые три результата

1. wingback chair (`wands/25898`)
2. 31.5 '' wide polyester wingback chair (`wands/1390`)
3. sherwen 28.5 '' wide velvet wingback chair (`wands/15079`)

Точные соответствия вне топ-10

- 24 '' wide velvet wingback chair (`wands/14165`) — прошёл первый отбор, оказался за пределами списка для реранкинга после RRF.

## wall design shelf

Запрос `456`. nDCG@10 = 0.562.

Первые три результата

1. wall shelf (`wands/5249`)
2. deans wall shelf (`wands/39755`)
3. wall shelf (`wands/30147`)

Точные соответствия вне топ-10

- 5 shelf wall mount wall shelf (`wands/12101`) — прошёл в реранкинг, оказался ниже десятого места.

## wrought tv stand

Запрос `369`. nDCG@10 = 0.582.

Первые три результата

1. chantrell tv stand for tvs up to 49 '' (`wands/36190`)
2. labounty tv stand for tvs up to 65 '' (`wands/22043`)
3. clower tv stand for tvs up to 85 '' (`wands/29430`)

Точные соответствия вне топ-10

- cockfosters tv stand for tvs up to 49 '' (`wands/25180`) — прошёл первый отбор, оказался за пределами списка для реранкинга после RRF.
