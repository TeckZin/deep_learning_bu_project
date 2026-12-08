# TA Feedback 12-07

1. We should select the model / architecture to report on - this need not be the leaderboard winner. We want one that accomplishes what we set out to do and fills our story. Has clear connection between model components and function, iterates well with K - they really care about K=1 -> K=4 improvement.
2. we have one leaderboard submission deadline of Wednesday midnight and can put in 3 submissions.  
3. Two seeds are perfectly fine to report on
4. Our validation split is perfectly fine to report with
5. Examples can be selected, though random is better
    - can zoom in to specifc interesting settings
    - should render each image separately to make into a panel on slides
6. Structuring of the presentation:
    i. Present an architecture w/ a structure and w/ motivations for components / decisions.
    ii. Then show that the architecture achieves those with qualitative examples. 
    iii. Go over metrics and leaderboard scoring later
    iv. Do not focus on the ablations - can be a later component if supports the previous parts
    v. Can then show other attempts / next steps if time permits

# My thoughts

1. T2 pipeline is likely cleanest. We can even present on the one with ViT-S. This may change however if UNet + SPADE is successful. 
2. Theories and motivations:
    - BIoU improved by using lightweight CNN
    - clDice removal from loss function - pinholes vs none
    - more resources to CNN? (if UNet used)
    - different input in the loop (if SPADE does well)
    - spatial z for information at each patch / pixel
3. Examples to show:
    - z helps the most
    - improves most over K
    - Question: Do we do a comparison of example across models?


