# FormCoach: data acquisition and training video script (≈ 13 minutes)

This video explains how the data was collected and prepared and how the models were trained. It follows the
slide deck **"FormCoach: Data Acquisition and Training"** one slide at a time. The slide number for each scene
is in its heading.

**How to record:**
- Present the slides full screen and record with Zoom, Loom, QuickTime, or Google Slides' recorder, narrating live.
- Where a scene says *[Optional cut-in]*, you can show 5–10 seconds of the real thing (Drive folder, a contact
  sheet, a training log). That's allowed in this video. The rule against showing code and notebooks applies
  only to the app demo video.
- Speak slowly. About 130 words per minute gives the timings below.

---

### Slide 1. Title (0:00–0:20)
"Hi, we're Group 1: Marianna, Brent and Nico. This video covers the other half of FormCoach: where our data came from, how we turned raw videos into training examples, and how we trained and evaluated our two custom models, a fine-tuned image classifier and a fine-tuned Gemini coach."

### Slide 2. What we had to train (0:20–0:55)
"FormCoach uses four models. Two are pretrained and used as they are: BlazePose, which finds body points on the phone, and Gemini's image model for the visual trainer. Two we trained ourselves. Model A, a MobileNetV3 image classifier that looks at the body at the bottom of a rep and names the form error. And Model B, Gemini 3.5 Flash, fine-tuned to turn all that evidence into one coaching decision and a short spoken cue. Everything in this video is about A and B."

### Slide 3. What one training example is (≈ 4 minutes; later timings shift by about 3 minutes)
"Let's be precise about what the models actually learn from, starting with Model A, the image classifier.

For Model A, one training example is one rep. A rep is a whole movement, down and back up, but the form errors we care about are most visible at one moment: the bottom. That's when the knees cave in, the torso tips forward, or the hips sag. So the pipeline finds the deepest point of each rep using the knee angle, or the elbow angle for push-ups. It keeps the three deepest frames, the bottom and the frames on either side of it, because a single frame can be blurry or slightly off.

For each of those frames we draw a square box around the body points with a 15% margin and crop it. That way the model sees the person, not the room. The crop is resized to 224 by 224 pixels, the input size MobileNetV3 expects. During training we randomly zoom, flip and change the brightness and contrast a little, so the model doesn't memorise one camera or one lighting setup. At prediction time the model scores all three crops and we average them, so one rep gets one answer.

The label comes from the file name of the clip, which we set when we imported or labelled it. There are 13 classes across three exercises. Squats have five: correct, knee valgus (the knees caving inward), forward lean (the chest tipping too far forward), insufficient depth (not getting the hips down to knee height), and heel lift (the heels coming off the floor). Lunges have four: correct, knee alignment (the front knee drifting far past the toes), forward lean, and insufficient depth. Push-ups have four: correct, hip sag (the hips dropping below the line from shoulders to ankles), elbow flare (the elbows pointing straight out to the sides), and partial range of motion (the chest never getting near the floor).

The model always outputs all 13 probabilities, but the app knows which exercise you picked, so it only compares the classes for that exercise. A squat can never be labelled as a push-up error. Alongside each crop we also save the joint angles at the bottom, like trunk lean, knee angles and how wide the knees are compared with the ankles. Those angles feed our baseline model and Model B.

For Model B, the Gemini coach, one example is a 'rep just finished' situation. It's exactly the package the app sends to the cloud after every rep. It contains the exercise and rep number, the camera view, how visible the body was, Model A's probability for every error, the joint-angle measurements, and what was detected on the last three reps. The bottom-of-rep crop is attached as an image.

The target is the reply a good coach would give, written as JSON. It has an action: coach to correct an error, praise for a good rep, hold to stay quiet when the evidence is weak, or reposition when it can't see you. It also has the error, a cue of at most 12 words that the phone speaks out loud, a one- or two-sentence explanation that must quote real measurements, a severity, and a short description that the image model uses to draw the correct form.

So, for example: a side-view squat, Model A says 'forward lean' with 85% confidence, the trunk is leaning 52 degrees, and the last two reps also leaned. The right reply is to coach forward lean, with a cue like 'Chest up, sit your hips back.' Severity goes up, because it keeps happening. The point of fine-tuning is to teach Gemini those judgement calls, including when not to say anything."

### Slide 4. Public datasets (1:35–2:25)
"Recording hundreds of labelled reps ourselves wasn't realistic in time, so we searched for public data that matches our exercises and errors. We used three datasets, all with licences that allow this kind of use. A Zenodo squat image set with good, bad-back and bad-heel folders. A Mendeley multi-view video set with 26 people filmed from three angles doing squats and push-ups, labelled good or bad. And REHAB24-6, where every lunge and push-up rep is marked correct or incorrect. This is also why we switched our third exercise from chest press to push-ups: nobody publishes chest-press form data. Our own recordings are kept for the final test set only."

### Slide 5. Getting the data into one place (2:25–3:00)
*[Optional cut-in: the Google Drive `formcoach` folder.]*

"Everything lives in one Google Drive folder that Colab can read: raw videos, public downloads, review sheets, processed data and training runs. Our import script reads each dataset's own folder layout and renames every clip to one convention: participant, exercise, error and take. So 'mdl4 squat knee valgus t101' is Mendeley subject 4. That name is the label, and the participant ID controls the train/validation split later."

### Slide 6. Labelling the 'bad' clips (3:00–3:45)
*[Optional cut-in: one contact-sheet image.]*

"The public videos said *that* form was bad, not *which* error it was. So for every bad clip, the script makes a contact sheet: six frames from the front, side and diagonal views. Each clip got one error label, or 'skip' when that error can't be seen from that camera angle or isn't one of ours, like a wide stance. We labelled 147 Mendeley clips this way with help from Claude looking at the sheets, then checked the uncertain ones ourselves: 50 squat clips and 54 push-up clips were kept."

### Slide 7. From video to crops (3:45–4:35)
"Then each video goes through the same pipeline the app uses. MediaPipe finds the 33 body points in every frame. We smooth them and track the knee angle, or the elbow angle for push-ups. Each dip and rise is one rep. For every rep we keep the three deepest frames, crop a square around the body with a margin, and save the joint angles too. These plots are our quality check: the blue line is the knee angle, and each shaded band is a detected rep."

### Slide 8. The dataset we trained on (4:35–5:05)
"In total: 6,454 reps and 11,831 crops from 45 people or image groups. It's very squat-heavy, because the image dataset is all squats. Ten of our 13 classes have data. The three lunge error classes are empty, because we ran out of time to label the REHAB lunge mistakes. That limitation shows up again in our results."

### Slide 9. Splitting without cheating (5:05–5:50)
"We split by person, never by rep, so the model is always tested on people it has never seen. Public data can only go to training or validation; the test set is reserved for our own recordings. We learned this the hard way. Our first run scored 98% on validation, which was too good to be true. The image dataset has no person IDs, and our first grouping scattered near-identical frames of the same person across training and validation. Grouping neighbouring images together fixed the leak, and the honest number dropped."

### Slide 10. Training Model A (5:50–6:35)
*[Optional cut-in: a few lines of the epoch log scrolling.]*

"Model A starts from MobileNetV3 pretrained on ImageNet. Stage one freezes the whole backbone and trains only a new 13-way output layer. That's our pretrained baseline. Stage two unfreezes the top 60 layers and fine-tunes them with a ten-times-smaller learning rate. We use class weights for the rare classes, light augmentation, and early stopping on validation loss. It trains in about 20 minutes on a free Colab T4 GPU, once we copied the images off Google Drive onto the Colab machine. Reading from Drive made every epoch crawl."

### Slide 11. Model A results (6:35–7:20)
"On the five held-out validation people, Model A gets 88% of reps right and 0.91 F1 at telling 'error' from 'correct'. On squats, the images clearly beat a classifier on joint angles alone: 91% versus 85%. Fine-tuning barely changes squats, because the pretrained features were already strong, but it lifts push-ups from 43 to 62%. Push-ups are still the weak spot: the model often calls a flared-elbow push-up correct. The confusion matrices show exactly where it goes wrong."

### Slide 12. Building Model B's data (7:20–8:00)
"For Gemini, we turned every rep into a situation, the exact evidence the app sends, and added tricky cases on purpose: low visibility, where it should ask you to move; uncertain, where it should hold back; and conflict, where Model A's label disagrees with the joint angles. A rule-based coach writes a draft reply for each. We reviewed 60 held-out situations by hand in a small review tool, and trained on about 900 examples."

### Slide 13. Fine-tuning Gemini (8:00–8:30)
"We fine-tuned Gemini 3.5 Flash with Vertex AI supervised tuning: three epochs, a small adapter, about 900 multimodal examples. Each one is the crop image plus the evidence, and the target reply in JSON. The job took about 20 minutes. One practical lesson: run the tuning cell once. When Colab disconnects, the job keeps running in the cloud. Restarting it creates a second paid job, which is how we ended up deleting five extra endpoints."

### Slide 14. Model B results (8:30–9:05)
"We compared the base and fine-tuned Gemini on the 60 reviewed situations. Both always returned valid JSON, short cues and real numbers. The fine-tuned model picked the right action 93% of the time, compared with 78%, and named the right error 95% of the time, compared with 85%. The biggest gains are on the hard cases: the base model almost never holds back or asks you to reposition, while the tuned model learned when to stay quiet. The cost is about 0.4 seconds more per reply."

### Slide 15. The bug our checks caught (9:05–9:40)
"Our first tuned model scored 97%, and it was wrong. When we counted the answers, 58 of 62 were 'step back so I can see you'. Our draft rule demanded that every joint on both sides of the body be visible, which never happens from the side. The model had just learned that default. We fixed the rule in the training code and in the app, rebuilt the data, re-reviewed it and retrained. The lesson: always look at what the model is actually saying, not just the score."

### Slide 16. From training to the app (9:40–10:00)
"Finally, Model A is exported to a 5-megabyte TensorFlow Lite file that runs on the phone. The tuned Gemini endpoint is plugged into our Cloud Run backend. Our next steps are recording our own test participants, labelling the lunge errors, and rewriting more of Gemini's training replies in our own words. Thanks for watching."
