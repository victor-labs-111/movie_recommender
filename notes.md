notes

- pop recall 0.073, itemknn 0.117 (random 80/20, K=10)
- itemknn recommends stuff people already watched?? check
- random split = training on ratings from the future. read the "are we really making much progress" paper (dacrema 2019), they say lots of results dont hold up with proper baselines/eval
- split by time instead, everyone gets the same cutoff date
- what does recall even mean here, i divide by K. look up definition
- ndcg
- matrix factorization? ALS / implicit feedback paper (hu koren volinsky)
- sparse users: does personalisation help for people with few ratings
