# FormCoach: data acquisition and training video (short version, about 6 minutes)

12 slides, 706 words. At a relaxed 130 words per minute this runs about 6 minutes with pauses.

The deck now shows only these 12 slides, in this order. The speaker notes on each slide match this script.

## Slide 1. Title (0:00–0:16)

This video covers how we collected the data for FormCoach and trained our two custom models: an image classifier that spots form errors, and a fine-tuned Gemini coach.

## Slide 2. Four models, two we trained (0:16–0:49)

FormCoach uses four models. BlazePose finds body points on the phone, and Gemini’s image model draws correct form; both are used as they are. We trained the other two: Model A, a MobileNetV3 classifier that names the form error at the bottom of each rep, and Model B, Gemini 3.5 Flash, fine-tuned to turn that evidence into one coaching decision and a short spoken cue.

## Slide 3. Public datasets (0:49–1:21)

Recording hundreds of labelled reps ourselves wasn’t realistic, so we used three public datasets with open licences: a Zenodo squat image set, a Mendeley video set of 26 people filmed from three angles doing squats and push-ups, and REHAB24-6 for lunges and push-ups. That’s also why push-ups replaced chest press: nobody publishes chest-press form data. Our own recordings are kept for testing only.

## Slide 4. Labelling the bad clips (1:21–1:53)

The public videos only said form was good or bad, not which error. So for each bad clip we made a contact sheet of frames from the front, side and diagonal, and gave it one error label, or skipped it if that error can’t be seen from that angle. We labelled 147 clips this way and checked the uncertain ones by hand.

## Slide 5. From video to crops (1:53–2:30)

Each video then goes through the same pipeline the app uses. MediaPipe finds 33 body points per frame, and the knee angle, or the elbow angle for push-ups, marks each rep. Errors show most at the bottom, so we crop the body from the three deepest frames at 224 pixels. Each rep gets one of 13 labels: correct, or a specific error for that exercise. In total: 6,454 reps and almost 12,000 crops.

## Slide 6. Splitting without cheating (2:30–2:57)

We split by person, never by rep, so the model is always tested on someone new. Our first run scored 98%, which was too good to be true: near-identical frames of the same person had landed in both training and validation. Grouping them together fixed the leak and gave us an honest number.

## Slide 7. Training Model A (2:57–3:28)

Model A starts from MobileNetV3 pretrained on ImageNet. First we freeze the backbone and train only a new 13-way output; that’s our baseline. Then we unfreeze the top 60 layers and fine-tune with a ten times smaller learning rate, class weights and early stopping. It takes about 20 minutes on a free Colab T4, once the images are copied off Drive.

## Slide 8. Model A results (3:28–3:55)

On held-out people, Model A gets 88% of reps right, and 0.91 F1 at telling an error from a correct rep. On squats, images beat joint angles alone, 91% versus 85%. Fine-tuning mostly helps push-ups, raising them from 43 to 62%, but they’re still the weak spot: flared elbows often get called correct.

## Slide 9. Test on our own recordings (3:55–4:26)

Then the real test: 25 clips we recorded ourselves, in a room the model had never seen. Model A fell from 88% to 15%: it called almost every rep correct. The joint-angle baseline held up much better, 79% on push-ups, because angles don’t depend on the background. The image model had learned what the public datasets look like, not the errors.

## Slide 10. Building and tuning Gemini (4:26–4:58)

For Gemini, every rep becomes a situation: the exact evidence the app sends, including Model A’s prediction, joint angles, visibility and the crop image. We added hard cases on purpose, like low visibility or Model A disagreeing with the angles, paired each with the reply a good coach would give, and fine-tuned Gemini 3.5 Flash on Vertex AI: 896 examples, three epochs.

## Slide 11. Model B results (4:58–5:29)

On 60 held-out situations, the fine-tuned model picked the right action 93% of the time versus 78% for base Gemini, and named the right error 95% versus 85%. A second run on another cloud project reached 95% and 97%, so the result reproduces. The big change: base Gemini almost never stays quiet, and the tuned model learned when to hold back.

## Slide 12. The bug our checks caught (5:29–6:02)

One lesson stood out. Our first tuned model scored 97%, but 58 of its 62 answers were ‘step back so I can see you’. Our training rule required every joint on both sides to be visible, which never happens from the side. We fixed the rule, retrained, and learned to always read what the model actually says, not just its score. Thanks for watching.
