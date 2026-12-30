from verl.utils.reward_score.macereason import compute_score
for gold,pred in [('35,71','35.71'),('25.3',r'8\sqrt{10}'),('0.5',r'\frac{1}{2}'),('1,234','1234'),('25.3','25.31')]:
 print(gold,pred,compute_score(r'\boxed{'+pred+'}',gold)['score'])
