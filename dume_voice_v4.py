#!/usr/bin/env python3
"""D.U.M.E. voice v4. Python 3.10+. No camera access, YOLO or motor driver.
--debug       Practice with simulated data. This is the default.
--ros-typed   Real detections plus keyboard input, microphone commands ignored.
--ros         Real detections and /voice_command (or set DEBUG=False).
--monitor     Show live input counts and ages once a second without publishing.
--test        Run offline checks. --examples lists English examples.
ROS inputs are std_msgs/String JSON. Outputs /dume/intent JSON and /dume/reply
plain text. Optional --speak uses eSpeak. No global positions or navigation.
Detection timestamps and ROS node clock must agree. Front XY estimates assume
horizontal range and positive-left bearings, relative to the camera, not map.
Tracker ages cannot be inferred when the producer reports zero for held tracks.
"""
DEBUG = True  # True = keyboard practice. False = live ROS 2 JSON topics.
SHOW_JSON = False  # True to inspect full dictionaries in keyboard mode.
SPEAK = False  # Optional local speech. Requires espeak-ng or espeak.
SEARCH_SECONDS = 45.0
CONFIRM_FRAMES = 2
import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache

MAX_AGE = 0.65
MAX_SKEW = 0.25
MIN_CONF = 0.70
NEAR_PERSON = 0.65
TIE_GAP = 0.20
ALIASES = {"water bottle":"bottle", "cell phone":"phone", "mobile phone":"phone",
           "cellphone":"phone", "smartphone":"phone", "sofa":"couch",
           "television":"tv", "dining table":"table", "coffee mug":"cup",
           "mug":"cup", "remote control":"remote", "rucksack":"backpack"}
PORTABLE = set("bottle cup phone remote book apple banana orange scissors spoon fork toothbrush pen ball wallet keys mouse sandwich".split()) | {"sports ball","wine glass","teddy bear"}
NOUNS = PORTABLE | set("chair table couch bed laptop refrigerator tv backpack door vase bowl keyboard clock bench umbrella".split())
def clean(s):
    if not isinstance(s,str) or len(s)>400:
        raise ValueError("Expected short English text")
    s = s.lower().replace("’","'").replace("what's","what is").replace("where's","where is")
    s = re.sub(r"\bwhats\b","what is",s)
    s = re.sub(r"\bim\b","i am",s)
    s = s.replace("i'm","i am").replace("don't","do not")
    tokens=[w for w in re.findall(r"[a-z0-9]+",s) if w!="please"]
    text=" ".join(tokens)
    return re.sub(r"^(?:hey dummy|hey dume|hey d u m e)\b","",text).strip()

def canonical(name):
    name=clean(name)
    if not name:
        raise ValueError("Missing object name")
    return ALIASES.get(name,name)

ALIASES.update({"mobile":"phone","iphone":"phone","smart phone":"phone",
                "waterbottle":"bottle","fridge":"refrigerator","handbag":"purse",
                "key":"keys","computer mouse":"mouse","coffee cup":"cup",
                "person":"person","glasses":"glasses","headphones":"headphones"})
NOUNS.update("bicycle car motorcycle bus truck cat dog suitcase tie scissors fork knife spoon carrot donut pizza cake monitor oven sink toaster microwave toilet plant suitcase purse lamp glass glasses headphones shoes jacket hat box charger wallet pillow notebook tablet trash bin watch wheelchair stroller".split())
NOUNS.update({"potted plant","hair drier","traffic light","teddy bear","wine glass","baseball bat","tennis racket","coffee table","trash can","object","thing"})
PORTABLE.update("tablet glasses headphones charger notebook watch".split())
# Map known label plurals. Extend NOUNS if the detector gains a new class.
# Producer vocabulary. Match "can" as a noun, without swallowing "can you".
CAMERA_NAMES = {'soda can': 'can', 'beer can': 'can', 'energy drink can': 'can', 'tin can': 'can', 'plastic water bottle': 'bottle', 'glass bottle': 'bottle', 'cup': 'cup', 'mug': 'cup', 'toilet paper roll': 'toilet paper', 'toilet paper': 'toilet paper', 'paper towel roll': 'paper towel', 'sneakers': 'shoe', 'boots': 'shoe', 'cardboard box': 'box', 'trash can': 'trash can', 'plastic bag': 'bag', 'backpack': 'backpack', 'stairs': 'stairs', 'door': 'door', 'white door': 'door', 'electrical cable': 'cable', 'extension cord': 'cable', 'keys': 'keys', 'headphones': 'headphones', 'eyeglasses': 'glasses', 'pen': 'pen', 'light switch': 'light switch', 'electric fan': 'fan', 'game controller': 'controller', 'wheelchair': 'wheelchair', 'phone': 'phone', 'remote control': 'remote', 'book': 'book'}
ALIASES.update(CAMERA_NAMES)
ALIASES.update({"potted plant":"plant","plants":"plant","sneaker":"shoe","boot":"shoe",
                "soda":"can","coke can":"can","pop can":"can","bin":"trash can",
                "power cord":"cable","wire":"cable","gamepad":"controller",
                "hand bag":"purse","handbag":"purse","eyeglass":"glasses",
                "tissue roll":"toilet paper","paper towels":"paper towel"})
NOUNS.update(CAMERA_NAMES.values())
NOUNS.update("skateboard toothbrush sink broccoli".split())
NOUNS.update({"baseball glove","baseball bat","hot dog","hair drier","laptop","tennis racket"})
PORTABLE.update({"can","controller","shoe","bag","paper towel","toilet paper"})
for word in sorted(NOUNS | set(ALIASES)):
    if not word.endswith("s"):
        ALIASES.setdefault(word+("es" if word.endswith(("ch","x")) else "s"),canonical(word))
ALIASES["people"]="person"

# Phrases use slots so the classifier learns intent separately from object names.
PATTERNS={
"approach": "go to @|take me to @|drive to @|bring me to @|move to @|approach @|get closer to @|go near @|go over to @|navigate to @|head toward @|move closer to @|roll over to @|go up to @|go towards @|drive over to @|take me near @|bring me closer to @|move towards @|i want to go to @|head to @",
"search":"find @|look for @|search for @|scan for @|help me find @|try to find @|find me @|look around for @|keep looking for @|search the room for @|look everywhere for @|search everywhere for @|track down @|start looking for @|check around for @|see if you can find @|look until you find @|keep searching for @|hunt for @|help me locate @",
"locate":"where is @|where can i see @|where did you see @|do you see @|is there @|can you see @|point out @|show me @|how far is @|how far away is @|tell me where @ is|is @ visible|which direction is @|how close is @|locate @|is @ nearby|where exactly is @|what is the closest @|what is the nearest @|which side is @ on",
"follow":"follow me|follow person 3|follow the person|follow that person|follow the person on my left|follow the person on my right|follow the person on the left|follow the person on the right|stay behind me|walk with me|come with me|keep following me|tag along with me|trail me|follow number 3|stay with me|follow the person in front of you|follow id 3",
"come":"come to me|come here|come over here|come closer to me|come over to me|move toward me|approach me|come to person 3|go to person 3|come this way|move closer to me|drive up to me",
"holding":"what am i holding|what is this that i am holding|what is in my hand|what is this in my hand|tell me what i am holding|what is he holding|what is she holding|what is the person holding|what is person 3 holding|what have i got in my hands|what is that person carrying|what am i carrying|what do i have in my hand|what is in her hand|what object am i holding|identify what i am holding|what is in his hands",
"list":"what do you see|list objects|what is around me|list everything|what is nearby|what objects do you see|what is in front of me|what can you see|describe my surroundings|describe the scene|what is visible|what is here|tell me what you see|what objects are around me|list all objects|what is around us|what is behind me|what do you see behind me|what is on my left|what is on my right|what do you see on the left|what can you see on the right",
"count":"count @|how many @ do you see|how many @ are there|how many @ are visible|count the number of @|how many @ can you see|how many @ are here|tell me how many @ you see|how many @ are in front of me",
"turn":"turn left|turn right|turn around|face left|face right|rotate left|rotate right|turn to the left|turn to the right|face the other way|make a u turn|rotate around",
"room":"go to %|take me to %|bring me to %|navigate to %|drive to %|head to %|go back to %|take me back to %|i want to go to %",
"status":"status|what are you doing|are you following me|what are you looking for|are you searching|what is your status|what are you currently doing|are you busy|current task",
"stop":"stop|halt|stop now|cancel|cancel that|stop moving|stop searching|stop following|stop following me|freeze|do not move|stop right now|abort|never mind|cancel navigation|cancel search|cancel everything|emergency stop|stop the wheelchair|wait|stay still",
"unknown":"hello|thank you|what time is it|go away|play some music|no|how are you|i am holding @|why is @ here|move @|pick up @|give me @|bring me @|i saw @|what is this|go forward|reverse|i like @|tell me a joke|put down @|do not go to @|what is your name|go to sleep|that is @|where am i|open the door|is this working|how much is @|help me|i need some water|what is the weather|i lost my train of thought"
}
ROOMS={"kitchen","bedroom","living room","bathroom","office","hallway","dining room","garage","entrance"}

# Exact control phrases remain separate from conversational predictions.
PATTERNS.update({
    "greeting":"hi|hi there|hello|hello there|hey|yo|sup|hey there|good morning|good afternoon|good evening|hello robot|hey buddy|hi buddy|hello friend|hey man|yo dude|hey robot|hi dummy|hi dume|hello dummy|hello dume|hi how are you|hey how are you|good to see you|greetings|anybody there|hey are you there|are you awake|are you there",
    "chat":"how are you|how are you doing|how is it going|how are things|what is up|how is your day|how have you been|how are you feeling|how do you feel|are you okay|you good|how is life|how is everything|what is new|hows it going|how you doing|can we talk|let us talk|talk to me|i am bored|i am good|i am fine|pretty good|great|doing good|doing well|i am doing well|i am tired|i am alright|i am happy|nice to meet you|i like you|you are funny|that was funny|that was terrible|that was bad|that was good|good bot|good job|cool|awesome|nice|okay|ok|lol|haha|that was awful|very funny",
    "identity":"who are you|tell me about yourself|what is your name|do you have a name|what do i call you|what are you|are you a robot|are you human|what should i call you|who made you|who built you|introduce yourself|what is your purpose|are you alive|who created you",
    "thanks":"thank you|thank you so much|thanks|thanks buddy|thanks a lot|thanks for the help|thank you for helping|appreciate it|i appreciate it|many thanks|thank you very much|thanks man|thank you dummy|thanks dude",
    "goodbye":"bye|goodbye|see you|good night|night|see you later|talk to you later|bye bye|catch you later|see you tomorrow|take care|so long",
    "joke":"joke|jokes|tell a joke|tell me a joke|say a joke|tell me something funny|say something funny|make me laugh|give me a joke|crack a joke|do you know a joke|do you know any jokes|tell me a funny joke|tell me a robot joke|tell me a dad joke|give me a dad joke|got any jokes|know any jokes|make a joke|i need a laugh|cheer me up|tell another joke|tell me another joke|one more joke|another joke|a joke|joke time|hit me with a joke|do a joke",
    "another":"another|another one|tell me another|one more|one more please|give me another one|next one|tell me one more|another one of those",
    "help":"help|what can you do|show commands|list commands|what can i ask you|how do i use you|what commands do you know|what can you help me with|show me what you can do|what are your features|how can you help me|what are my options|give me some examples|help me|what do you do|what can you say",
    "repeat":"say that again|repeat|repeat that|repeat yourself|what did you say|say it again|could you repeat that|pardon|i did not hear you|repeat the last message|repeat your answer|what was that|what did you just say",
    "clock":"what time is it|what time is it now|tell me the time|what is the time|give me the time|time check|time|what day is it|what is the date|what is today|what day is it today|what is the date today|tell me the date|today s date|date",
    "pause":"pause|pause search|pause the search|hold on|hold up|pause following|pause that|pause for a moment|take a break|pause the current task|pause the task|pause looking|wait a second",
    "resume":"continue|resume|continue searching|resume search|resume the search|continue the search|keep searching|keep looking|carry on|pick up where you left off|unpause|resume looking",
    "sensors":"check sensors|sensor status|are the cameras working|check the cameras|camera status|is the camera working|is your camera on|are your sensors working|check your sensors|what sensors are online|can you see anything right now|do you have camera data|check perception",
    "people_info":"who do you see|who is here|who is nearby|who is in front of me|where are the people|do you see anyone|is anyone there|is anybody nearby|who is the closest person|where is the nearest person|where is person 3|how far is person 3|list people|list the people|list the people you see|tell me who you see|describe the people|what people can you see|who is closest to me|which person is closest|who is on my left|who is on my right",
    "unsupported":"dock|go home|return to base|charge yourself|dock yourself|check the battery|check your battery|what is your battery level|how much battery do you have|battery status|battery level|call for help|call emergency services|call my mom|call someone|send a text|pick it up|pick up @|bring me @|give me @|read this|read the sign|open the door|unlock the door|take a picture|go faster|speed up|slow down|back up|reverse|go forward|drive forward|move backwards|is it safe to cross|is the way clear|can i cross|are there stairs|where am i|what is my location|remember this location|save this room|take me home|turn on the lights",
    "quiet":"mute|be quiet|quiet|stop talking|stop speaking|shut up|silence|mute your voice|turn off your voice",
    "speak":"unmute|speak again|turn on your voice|unmute your voice|start talking again|you can talk again"
})
PATTERNS["unknown"]="go away|no|i like @|move @|i saw @|what is this|go to sleep|that is @|what is the weather|i need some water|i lost my train of thought|i am holding @|let me think|why is @ here|i saw it yesterday|what is the meaning of life|i am going to the store|somebody said follow me|i saw a video|hey look at this|i do not know|did you hear about the game|where did i put the car|pretend to drive|he told me to stop|i bought a new phone|i said no|i want pizza|music|tell me a story|play some music"
PATTERNS["find_person"]="find person 3|look for person 3|find the nearest person|find a person|where is the closest person|who is the nearest person|show me the nearest person|locate person 3"
PATTERNS["search"]+="|can you help me find @|try looking for @|scan the room for @|check for @|search around for @|look around the room for @|start searching for @|let me know when you see @|let me know if you see @|keep an eye out for @|tell me when you spot @|see if you can spot @|help me look for @"
PATTERNS["approach"]+="|get me closer to @|head over to @|move near @|roll toward @|take me over to @|drive me to @|let us go to @|position me near @"
PATTERNS["list"]+="|what can you see behind me|what is in the rear|what do you see in the back|what objects are behind me|what is to my right|what is to my left|describe what you can see|describe what is in front of me|what is straight ahead|show me what is nearby"
PATTERNS["locate"]+="|where can i find @|what is the distance to @|how far is @ from me|is @ on my left|is @ on my right|tell me the distance to @|do you see @ on the right|what side is @ on"
PATTERNS["follow"]+="|follow the person to my left|follow the person to my right|follow that person on the left|follow that person on the right|keep up with me|stay close to me|start following me|start following person 3"
PATTERNS["status"]+="|what is your current task|what are you searching for|what are you tracking|who are you following|what are you up to|what task is running"
PATTERNS["stop"]+="|stop everything|cancel my command|abort the search|quit following me|stop the search|cancel the task|stop looking|do not follow me|stop it|stop that|cancel the search"
PATTERNS["stop"]=PATTERNS["stop"].replace("|do not follow me","")
JOKES=[
    "My LiDAR just asked for a raise. It says it covers every angle.",
    "I asked my wheels where they wanted to go. They said they were tired of going in circles.",
    "I told my map a secret. Now everyone knows where I stand.",
    "I tried stand-up comedy once. The wheels made it more of a rolling commentary.",
    "I finally found the missing remote. My reward was getting turned off.",
    "I entered a staring contest with the fridge. It blinked every time someone opened the door.",
    "My camera and I had an argument. We both needed a little perspective.",
    "My navigation system started a band. It already had a great sense of direction.",
    "I tried to write a joke about a broken sensor. I got no feedback.",
    "My first driving lesson was short. The instructor said take a left, and I took the whole wheel.",
    "I told my computer I needed space. It deleted my downloads.",
    "My favorite dance is the robot. Apparently I make it look effortless.",
    "I applied for a job at the bakery. They said I was on a roll.",
    "I named my two wheels Wi and Fi. When we lose connection, they drift apart.",
    "My robot friend got a parking ticket. Apparently thinking about moving still counts as parking.",
    "I started a book about gravity. I can put it down. Picking it back up is the problem."
]
SOCIAL={"greeting","chat","identity","thanks","goodbye","joke","another","help","repeat","clock","sensors","people_info","find_person","unsupported"}
PATTERNS["fact"]="tell me a fact|tell me something interesting|give me a fun fact|fun fact|teach me something|what is lidar|how does lidar work|tell me a robot fact|tell me another fact|tell me something cool|give me some trivia"
SOCIAL.add("fact")
PATTERNS["chat"]+="|how old are you|what is your favorite food|are you tired|can we be friends|do you sleep|what do you eat|do you like music|what is your favorite color|do you have feelings|i am sad|i feel sad|i am excited|not bad|how was your day|hey hows it going|how are you today"
PATTERNS["identity"]+="|tell me something about yourself|who programmed you"
PATTERNS["joke"]+="|do you know any good jokes|can you tell me a joke|tell me a tech joke|give me your best joke|say something hilarious"
PATTERNS["greeting"]+="|hello how are you|hey how are you doing|hey how is it going"
PATTERNS["people_info"]+="|who is to my left|who is to my right"
PATTERNS["unsupported"]+="|can you sing|sing me a song|play a song|is it safe to move|go to the charging station"
FACTS=["LiDAR estimates distance by measuring light. Some scanners use timing and others use triangulation.",
       "A 2D laser scanner sees a slice of a room. A tabletop can sit above that slice.",
       "Odometry estimates motion over time. Tiny errors can add up over a long trip.",
       "A depth camera can give a distance for each pixel that has a valid measurement.",
       "A tracking ID is temporary. It can change when a person disappears behind furniture.",
       "A map can tell you where a wall is without knowing what colour it is."]
EXACT={s:k for k,ps in PATTERNS.items() for s in ps.split("|") if "@" not in s and "%" not in s}

def examples():
    for label,series in PATTERNS.items():
        for template in series.split("|"):
            slots=("my phone","the chair","a bottle","the nearest cup","that book","the chair on the left","the rightmost bottle","the closest phone","the left chair","the right chair") if "@" in template else ("the kitchen","my bedroom") if "%" in template else ("",)
            if label=="count":
                slots=("chairs","bottles","people","objects","phones")
            for slot in slots:
                s=template.replace("@",slot).replace("%",slot)
                yield label,s
                yield label,"please "+s
                if label in ("follow","search","come","approach","turn","room","joke","repeat","help","pause","resume"):
                    for prefix in ("can you ","would you ","will you "):
                        yield label,prefix+s
                if not s.startswith(("what ","where ","how ","do ","is ","are ","i ","can ","which ","why ")):
                    yield label,"could you "+s

@lru_cache(maxsize=12)
def noun_regex(extra):
    keys=NOUNS | set(ALIASES) | set(extra)
    return re.compile(r"\b(?:"+"|".join(map(re.escape,sorted(keys,key=lambda k:(-len(k),k))))+r")\b")
ROOMS.update({"washroom","front door"})
ROOM_RE=re.compile(r"\b(?:"+"|".join(sorted(ROOMS))+r")\b")

def slots(text,extra=()):
    rooms=ROOM_RE.findall(text)
    masked=ROOM_RE.sub("place",text)
    rx=noun_regex(extra)
    # "Can you find a can?" needs only the second can to fill an object slot.
    masked=re.sub(r"\bcan(?= (?:you|i|we|he|she|they|it|do|find|see|help|look|tell|go|take|spot)\b)", "auxiliarycan",masked)
    names=[canonical(x) for x in rx.findall(masked)]
    def replace(m):
        return "person" if canonical(m[0])=="person" else "item"
    return re.sub(r"\b\d+\b","number",rx.sub(replace,masked).replace("auxiliarycan","can")),names,rooms

def features(text):
    words=text.split()
    padded=["^"]+words+["$"]
    return sorted(set(["w:"+w for w in words]+["b:"+a+" "+b for a,b in zip(padded,padded[1:])]+
                      ["c:"+w[i:i+3] for w in words for i in range(len(w)-2)]))

class IntentModel:
    """Multiclass averaged perceptron using sparse word, pair and character features."""
    def __init__(self):
        data=sorted(set((slots(clean(s))[0],k) for k,s in examples()))
        self.size=len(data)
        data=[(features(s),k) for s,k in data]
        self.weights=defaultdict(Counter)
        total=defaultdict(Counter)
        last=defaultdict(Counter)
        rng=random.Random(12)
        steps=0
        for _ in range(24):
            mistakes=0
            rng.shuffle(data)
            for X,label in data:
                steps+=1
                scores=self.score(X)
                guess=max(scores,key=scores.get)
                if guess==label:
                    continue
                mistakes+=1
                for f in X:
                    for k,delta in ((label,1),(guess,-1)):
                        total[f][k]+=(steps-last[f][k])*self.weights[f][k]
                        last[f][k]=steps
                        self.weights[f][k]+=delta
            if mistakes==0:
                # With no changes another pass repeats the same weights.
                steps+=(23-_)*len(data)
                break
        for f,d in self.weights.items():
            for k,w in d.items():
                d[k]=(total[f][k]+(steps-last[f][k])*w)/steps
    def score(self,X):
        scores=dict.fromkeys(PATTERNS,0.)
        for f in X:
            for k,v in self.weights.get(f,{}).items():
                scores[k]+=v
        return scores
    def predict(self,text):
        scores=self.score(features(text))
        first,second=sorted(scores,key=scores.get,reverse=True)[:2]
        return first,round(scores[first]-scores[second],2)

def load_model():
    import base64, zlib
    # Only JSON numbers and dictionaries, no pickle or executable model payload.
    model=IntentModel.__new__(IntentModel)
    model.size,model.weights=json.loads(zlib.decompress(base64.b64decode(WEIGHTS)))
    return model

def strip_request(text):
    return re.sub(r" please$","",re.sub(r"^(?:(?:please|can you|could you|would you|will you) )+","",text))
def grammar(label):
    # Only explicit request shapes can yield actionable *proposals*.
    item=r"(?:(?:a|an|the|my|that|this|nearest|closest|left|right|leftmost|rightmost) )*item(?: on (?:my |the )?(?:left|right))?"
    parts=[]
    for phrase in PATTERNS[label].split("|"):
        parts.append(phrase.replace("@",item).replace("%",r"(?:(?:the|my) )?place").replace("3","number"))
    return re.compile("(?:"+"|".join(parts)+")")
CHECKS={k:grammar(k) for k in ("approach","search","follow","come","room","turn","stop")}
def classify(text,names=()):
    text=clean(text)
    if re.fullmatch(r"(?:who|what|how many people|how many persons|is anyone|is anybody|are there people|are there any people|which people)(?: is| are| s)? (?:behind me|behind us|in the back|at the back)",text):
        if not text.startswith("what"):
            return "rear_people",0.,[],[]
    if re.fullmatch(r"(?:where is|how far is) person \d+",text):
        return "people_info",0.,["person"],[]
    masked,items,rooms=slots(text,names)
    label,margin=MODEL.predict(masked)
    shape=strip_request(masked)
    exact=EXACT.get(strip_request(text))
    if exact in ("stop","quiet","speak","pause","resume"):
        label=exact
    elif re.search(r"\b(?:no|not|never|dont|stop|cancel|instead|except|unless|then|ignore|and|or|without)\b",text):
        label="unknown"
    elif label in ("stop","quiet","speak","pause","resume") or margin<.8:
        label="unknown"
    elif label in CHECKS and not CHECKS[label].fullmatch(shape):
        label="unknown"
    elif label=="holding" and not re.search(r"\b(holding|hand|hands|carrying)\b",text):
        label="unknown"
    if label not in ("list","stop","follow","unsupported","room") and set(text.split()) & {"rear","behind","back"} and "back to" not in text:
        label="unknown"
    if strip_request(text)=="go to the charger":
        label="unsupported"
    if exact in ("unsupported","status") or (exact in SOCIAL and label in SOCIAL | {"unknown"}):
        label=exact
    return label,margin,items,rooms

def num(x):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError("Invalid number or missing measurement")
    return x

def confidence(c):
    c=num(c)
    if not 0<=c<=1:
        raise ValueError("Confidence must be between zero and one")
    return c

def point(d,a):
    a=math.radians(a)
    return (d*math.cos(a),d*math.sin(a))

def measure(r):
    if r.get("about",False):
        raise ValueError("Estimated support-surface depth. Direct range needed.")
    if confidence(r.get("confidence"))<MIN_CONF:
        raise ValueError("Detection confidence too low")
    d,a=num(r.get("meters")),num(r.get("degrees"))
    if not 0<d<=20 or abs(a)>180 or r.get("depth_valid",True) is not True:
        raise ValueError("Invalid range or bearing")
    return d,a,point(d,a)

def reply(status,message,**fields):
    return dict(status=status,message=message,**fields)

FEEDS=("/objects","/people","/back/objects","/back/people")
REPORT_CONF=.40  # naming only, no relaxation of the target threshold

@lru_cache(maxsize=512)
def object_name(name):
    return canonical(name)

class Live:
    def __init__(self):
        self.frames={}

    def update(self,topic,msg,now):
        if topic not in FEEDS:
            raise ValueError("Use /objects or /people")
        t=num(msg.get("time"))
        if not -.05<=now-t<=MAX_AGE:
            raise ValueError("Detection time is stale or in the future")
        if topic in self.frames and t<self.frames[topic]["time"]:
            raise ValueError("Out-of-order frame")
        if topic in ("/objects","/back/objects"):
            rows=msg["objects"]
            if not isinstance(rows,list) or len(rows)>150:
                raise ValueError("Bad objects list")
            validated=[]
            for r in rows:
                label=object_name(r["name"])
                age=num(r.get("age",0.))
                if age<0 or type(r.get("about",False)) is not bool:
                    raise ValueError("Invalid age or about flag")
                if abs(num(r["degrees"]))>180:
                    raise ValueError("Invalid object bearing")
                confidence(r["confidence"])
                if r.get("meters") is not None:
                    num(r["meters"])
                if now-t+age>MAX_AGE:
                    continue
                validated.append(dict(r,name=label,age=age,about=r.get("about",False),
                                      meters=None if topic.startswith("/back/") else r.get("meters")))
            msg=dict(msg,objects=validated)
        else:
            n=msg["count"]
            if type(n)!=int or not 0<=n<=100 or any(
                not isinstance(msg[k],list) or len(msg[k])!=n
                for k in ("ids","confidence","degrees","meters")):
                raise ValueError("Inconsistent people arrays")
            if any(type(i)!=int for i in msg["ids"]) or len(set(msg["ids"]))!=n:
                raise ValueError("Invalid person IDs")
            for a,c,d in zip(msg["degrees"],msg["confidence"],msg["meters"]):
                confidence(c)
                if abs(num(a))>180:
                    raise ValueError("Invalid person bearing")
                if d is not None:
                    num(d)
            if topic=="/back/people":
                msg=dict(msg,meters=[None]*n)
        self.frames[topic]=msg

    def frame(self,k,now):
        m=self.frames.get(k)
        if not m or not -.05<=now-m["time"]<=MAX_AGE:
            raise ValueError("No fresh "+k+" frame. Check the perception feed and clock.")
        if "objects" in m:
            return dict(m,objects=[r for r in m["objects"] if now-m["time"]+r["age"]<=MAX_AGE])
        return m

    def holding(self,objects,now,text):
        people=self.frame("/people",now)
        if abs(people["time"]-objects["time"])>MAX_SKEW:
            raise ValueError("Camera observations are too far apart in time")
        ids=people["ids"]
        explicit=re.search(r"\bperson (\d+)\b",text)
        if explicit:
            wanted=int(explicit[1])
            if wanted not in ids:
                return reply("missing","That person is not visible.")
            i=ids.index(wanted)
        elif len(ids)!=1:
            return reply("clarify","Which person? Use a visible person ID.",visible_ids=ids)
        else:
            i=0
        _,_,person=measure({k:people[k][i] for k in ("degrees","meters","confidence")})
        near=[]
        uncertain=False
        for r in objects["objects"]:
            name=canonical(r["name"])
            if name not in PORTABLE or abs(people["time"]-objects["time"]+r["age"])>MAX_SKEW:
                continue
            try:
                _,_,p=measure(r)
            except ValueError:
                uncertain=True
                continue
            gap=math.dist(person,p)
            if gap<=NEAR_PERSON:
                near.append((gap,name))
        near.sort()
        if uncertain or not near:
            return reply("uncertain","I can't reliably identify an object near this person.")
        if len(near)>1:
            return reply("clarify","Several objects are nearby. I can't tell which is held.",
                         candidates=[n for _,n in near])
        gap,name=near[0]
        return reply("possible",f"I see a {name} near person {ids[i]}. I can't confirm they are holding it.",
                     person_id=ids[i],object=name,separation_m=round(gap,2))

    def resolve(self,label,entities,text,now):
        if label=="stop":
            return reply("stop_requested","Stop intent recognized. Preview only, no hardware connected.")
        if label=="unknown":
            return reply("clarify","Try 'go to the chair', 'where is my phone?' or 'what am I holding?'")
        objects=self.frame("/objects",now)
        rows=objects["objects"]
        if label=="holding":
            return self.holding(objects,now,text)
        if len(entities)!=1:
            return reply("clarify","Specify one detected object class.")
        name=entities[0]
        matches=[r for r in rows if name in ("object","thing") or canonical(r["name"])==name]
        if not matches:
            return reply("missing",f"No {name} in the current frame.")
        # Describe imperfect observations but never turn them into approach points.
        if len(matches)==1 and label=="locate":
            r=matches[0]
            if r["confidence"]<MIN_CONF or r["about"] or r["meters"] is None:
                a=r["degrees"]
                direction=("left" if a>0 else "right" if a<0 else "ahead")
                why=("depth unavailable" if r["meters"] is None else
                     "depth estimated from the supporting surface" if r["about"] else "low confidence")
                return reply("uncertain",f"Possible {r['name']} {direction}, {why}.",
                    hint=dict(name=r["name"],degrees=a,confidence=r["confidence"],age=r["age"],
                              about=r["about"],time=objects["time"],source="/objects"))
        candidates=[]
        for r in matches:
            d,a,p=measure(r)
            candidates.append((d,a,p,canonical(r["name"]),r["confidence"]))
        words=set(text.split())
        left=bool(words & {"left","leftmost"})
        right=bool(words & {"right","rightmost"})
        closest=bool(words & {"closest","nearest"})
        if left and right:
            return reply("clarify","Choose left or right.")
        if left or right:
            sign=1 if left else -1
            candidates=[c for c in candidates if c[1]*sign>0]
            if not candidates:
                return reply("missing","No match on that side.")
            if words & {"leftmost","rightmost"}:
                candidates.sort(key=lambda c:-sign*c[1])
                if len(candidates)>1 and abs(candidates[0][1]-candidates[1][1])<5:
                    return reply("clarify","Bearings too similar.")
                candidates=candidates[:1]
        if len(candidates)>1:
            candidates.sort()
            if not closest or candidates[1][0]-candidates[0][0]<TIE_GAP:
                return reply("clarify","Several matches. Specify a side or a unique nearest object.",
                             bearings=[c[1] for c in candidates])
        d,a,p,name,score=candidates[0]
        row=next(r for r in matches if r["degrees"]==a and r["meters"]==d and r["name"]==name)
        side=f"{abs(a):g} degrees "+("left" if a>0 else "right") if a else "straight ahead"
        return reply("target_preview" if label=="approach" else "answer",
            f"{name.capitalize()} at {d:g} m, {side}.",
            observation=dict(name=name,meters=d,degrees=a,time=objects["time"],source="/objects",
                coordinates="front_camera_horizontal",about=row["about"],age=row["age"],
                estimated_seen_time=objects["time"]-row["age"],
                detection_confidence=score,estimated_forward_m=round(p[0],3),
                estimated_left_m=round(p[1],3)))


    def people(self,now,text,locked=None):
        p=self.frame("/people",now)
        explicit=re.search(r"\b(?:person|number|id) (\d+)\b",text)
        ids=p["ids"]
        wanted=locked if locked is not None else (int(explicit[1]) if explicit else None)
        if wanted is None:
            options=ids
            if "left" in text or "right" in text:
                sign=1 if "left" in text else -1
                options=[v for v,a in zip(ids,p["degrees"]) if sign*num(a)>0]
            if len(options)!=1:
                return reply("clarify","Select one visible person by ID.",visible_ids=ids)
            wanted=options[0]
        if wanted not in ids:
            return reply("lost","Selected track disappeared. Give a new command.",person_id=wanted)
        i=ids.index(wanted)
        row={k:p[k][i] for k in ("meters","degrees","confidence")}
        d,a,xy=measure(row)
        return reply("tracking",f"Person {wanted}, {d:g} m, {a:g} degrees.",
                     person_id=wanted,observation=dict(time=p["time"],meters=d,degrees=a,source="/people",coordinates="front_camera_horizontal",
                     detection_confidence=row["confidence"],estimated_forward_m=round(xy[0],3),
                     estimated_left_m=round(xy[1],3)))

class Engine(Live):
    """A command starts at most one live task. New frames drive updates."""
    def __init__(self):
        super().__init__()
        self.task=None
        self.last_voice=-math.inf
        self.serial=0
        self.last_now=None
        self.paused=None
        self.last_reply=""
        self.last_joke=""
        self.joking=False
        self.jokes=[]
        self.muted=False

    def end(self,status,message,**fields):
        self.task=None
        self.paused=None
        return reply(status,message,**fields)

    def watchdog(self,now):
        if self.last_now is not None and now<self.last_now-.05:
            self.frames.clear()
            self.last_voice=-math.inf
            self.last_now=now
            return self.end("canceled","Clock reset; waiting for fresh data.")
        self.last_now=now
        if self.paused and now-self.paused[0]>60:
            self.paused=None
        if self.task:
            if now-self.task["started"]>=SEARCH_SECONDS and self.task["kind"]=="search":
                return self.end("timeout","Search expired. No confirmed detection.")
            try:
                self.frame(self.task["topic"],now)
            except ValueError as e:
                return self.end("lost",str(e))

    def begin(self,d,now):
        text=clean(d["text"])
        if not text:
            if re.fullmatch(r"(?i)\s*hey (dummy|dume)[!.? ]*",d["text"]):
                text="hi"
            else:
                return reply("clarify","What would you like me to do?")
        names=tuple(sorted({r["name"] for r in self.frames.get("/objects",{}).get("objects",[])
                            if r["name"] not in NOUNS and r["name"] not in ALIASES}))
        k,margin,items,rooms=classify(text,names)
        if k=="stop":
            self.last_voice=max(self.last_voice,now)
            self.serial+=1
            return dict(intent=k,**self.end("stopped","Local task canceled. No motor control."))
        stamp=num(d.get("time"))
        if not -.05<=now-stamp<=4 or stamp<=self.last_voice:
            return reply("ignored","Expired, duplicate or out-of-order voice message.")
        self.last_voice=stamp
        if confidence(d.get("confidence"))<MIN_CONF:
            return self.end("uncertain","Low speech confidence. Please repeat.")
        if k in ("search","approach","follow","come","turn","room","unknown"):
            self.task=None
            self.paused=None
            self.serial+=1
        result=self.interpret(k,text,items,rooms,now)
        self.joking=(k=="joke" or (self.joking and k in ("another","repeat")))
        return dict(intent=k,model_margin=margin,voice_time=stamp,speech_confidence=d["confidence"],
                    upstream_action=d.get("action"),upstream_place=d.get("place"),**result)

    def talk(self,k,text,now):
        def say(s,**extra):
            return reply("answer",s,**extra)
        if k=="fact":
            if "lidar" in text:
                return say(FACTS[0])
            self.fact_index=(getattr(self,"fact_index",-1)+1)%len(FACTS)
            return say(FACTS[self.fact_index])
        if k=="repeat":
            return say(self.last_reply or "I haven't answered anything yet.")
        if k=="another" and not self.joking:
            return reply("clarify","Another joke? Say 'tell me a joke'.")
        if k in ("joke","another"):
            if not self.jokes:
                self.jokes=JOKES.copy()
                random.shuffle(self.jokes)
                if self.jokes[-1]==self.last_joke:
                    self.jokes.reverse()
            self.last_joke=self.jokes.pop()
            return say(self.last_joke)
        if k=="greeting":
            if "how are" in text:
                return say("Hey! I'm ready to help. How are you doing?")
            return say(random.choice(["Hey! What can I help you with?", "Hi! Want to look for something or hear a joke?", "Hello! I'm D.U.M.E. What's up?"]))
        if k=="identity":
            return say("I'm D.U.M.E., a robot assistant built by the D.U.M.E. team. I interpret commands and describe camera detections.")
        if k=="thanks":
            return say(random.choice(["You're welcome!", "Anytime.", "Glad I could help."]))
        if k=="goodbye":
            return say("See you later!" + (" Your current task is still active." if self.task else ""))
        if k=="clock":
            return say(time.strftime("Today is %A, %B %d, %Y." if re.search(r"\b(date|day|today)\b",text) else "It's %I:%M %p."))
        if k=="help":
            return say("Try 'find my phone', 'follow person 3', 'what's behind me', 'check sensors', 'pause', or 'tell me a joke'. I can propose targets but cannot drive.")
        if k=="unsupported":
            return reply("unsupported","I can't do that with this setup. Ask for help to hear what I can do.")
        if k=="sensors":
            states={t:bool(t in self.frames and -.05<=now-self.frames[t]["time"]<=MAX_AGE)
                    for t in FEEDS}
            return say("Detection feeds: "+", ".join(n[1:].replace("/"," ") + (" recent" if v else " missing or stale") for n,v in states.items()),recent=states)
        if k in ("people_info","find_person"):
            wanted=re.search(r"\bperson (\d+)\b",text)
            if wanted and int(wanted[1])>=1001 and int(wanted[1]) not in self.frames.get("/people",{}).get("ids",[]):
                rear=self.frame("/back/people",now)
                if int(wanted[1]) in rear["ids"]:
                    idx=rear["ids"].index(int(wanted[1]))
                    if rear["confidence"][idx]>=REPORT_CONF:
                        return reply("answer",f"Rear camera track {wanted[1]}, distance unavailable.",
                                     source="/back/people",degrees=rear["degrees"][idx],meters=None)
                return reply("missing","That rear track isn't visible.")
            p=self.frame("/people",now)
            matches=[]
            for i,v in enumerate(p["ids"]):
                if wanted and int(wanted[1])!=v:
                    continue
                a=num(p["degrees"][i])
                if abs(a)>180 or confidence(p["confidence"][i])<MIN_CONF:
                    continue
                if ("left" in text and a<=0) or ("right" in text and a>=0):
                    continue
                d=p["meters"][i]
                if d is not None and not 0<num(d)<=20:
                    d=None
                matches.append((v,a,d))
            if not matches:
                return say("No matching confident person detection in the front view.")
            if "nearest" in text or "closest" in text:
                if any(d is None for v,a,d in matches):
                    return reply("uncertain","Some distances are unavailable.")
                matches.sort(key=lambda m:m[2])
                if len(matches)>1 and matches[1][2]-matches[0][2]<TIE_GAP:
                    return reply("clarify","Two people are at about the same distance.")
                matches=matches[:1]
            return say(" ".join(f"Person {v}, "+("left" if a>0 else "right" if a<0 else "ahead")+
                        (f", {d:g} metres." if d else ", distance unknown.") for v,a,d in matches[:5]),
                        visible_ids=[r[0] for r in matches])
        if "food" in text or "eat" in text:
            return say("I run on electricity. If I could order lunch, I'd try chips.")
        if "favorite color" in text:
            return say("I'd pick teal. It stands out nicely on a dark map.")
        if "friends" in text:
            return say("I'm a robot assistant. I'm always up for a chat or a joke.")
        if "old are you" in text:
            return say("I have a version number instead of a birthday. This is version four.")
        if "you tired" in text or "sleep" in text:
            return say("I don't get tired, but I do appreciate a clean shutdown.")
        if "feelings" in text:
            return say("I can talk about emotions, but I don't experience them.")
        if "music" in text:
            return say("I can't play music, but I've heard robots are good at keeping time.")
        if "sad" in text:
            return say("I'm sorry you're feeling down. I can keep you company with a joke or a fun fact.")
        if "bored" in text:
            return say("Want to hear a robot joke?")
        if "tired" in text:
            return say("Long day? We can take a break.")
        if re.search(r"\b(bad|awful|terrible)\b",text):
            return say("Fair. That one needs a firmware update.")
        if text in ("i am good","i am fine","pretty good","doing good","doing well","i am doing well","i am happy"):
            return say("Glad to hear it. What are we doing next?")
        if text in ("good bot","good job","i like you","you are funny","that was funny","very funny","lol","haha"):
            return say("Thanks! I'll take that as a good sign.")
        if text in ("ok","okay","great","cool","awesome","nice"):
            return say("Got it.")
        if "meet" in text:
            return say("Nice to meet you too!")
        return say("I'm here and ready to help. How are you doing?")

    def interpret(self,k,text,items,rooms,now):
        if k=="rear_people":
            p=self.frame("/back/people",now)
            rear=[dict(id=v,degrees=a,confidence=c,meters=None)
                  for v,a,c in zip(p["ids"],p["degrees"],p["confidence"]) if c>=REPORT_CONF]
            return reply("answer",f"Rear camera reports {len(rear)} {'person' if len(rear)==1 else 'people'}. No depth information.",
                         source="/back/people",count=len(rear),people=rear)
        if k in SOCIAL:
            return self.talk(k,text,now)
        if k=="quiet" or k=="speak":
            self.muted=k=="quiet"
            return reply("answer","Voice muted." if self.muted else "Voice on.")
        if k=="pause":
            if not self.task:
                return reply("answer","Search is paused." if self.paused else "No active task.")
            old=self.task
            self.task=None
            if old["kind"]=="search":
                self.paused=(now,old["text"],old["name"])
                return reply("paused","Search paused. Say resume within a minute.")
            return reply("stopped","Follow canceled. Select a person again to follow.")
        if k=="resume":
            if not self.paused:
                return reply("clarify","No paused search. Give a new command.")
            _,query,name=self.paused
            self.frame("/objects",now)
            self.paused=None
            self.serial+=1
            return self.interpret("search",query,[name],[],now)
        if k=="status":
            if self.task:
                return reply("answer",("Searching for "+self.task["name"] if self.task["kind"]=="search"
                             else "Tracking person "+str(self.task["target"]))+".")
            return reply("answer","Search paused." if self.paused else "Idle.")
        if k=="room":
            return reply("room_request","Named room needs a saved navigation goal.",place=rooms[0])
        if k=="turn":
            return reply("turn_request","Turn requested.",direction=next(
                (side for side in ("left","right") if side in text),"around"))
        if k in ("follow","come"):
            result=self.people(now,text)
            if result["status"]=="tracking":
                if k=="follow":
                    obs=result["observation"]
                    self.task=dict(kind=k,text=text,started=now,topic="/people",
                                   target=result["person_id"],previous=obs)
                else:
                    result["status"]="person_preview"
            return result
        if k=="list":
            rear=bool(set(text.split()) & {"rear","back","behind"})
            rows=self.frame("/back/objects" if rear else "/objects",now)["objects"]
            side=1 if "left" in text else -1 if "right" in text else 0

            names=[r["name"] for r in rows if r["confidence"]>=REPORT_CONF
                   and (not side or num(r["degrees"])*side>0)]
            return reply("answer",("Reported objects: "+", ".join(names)) if names else "No confident detections.",objects=names,
                         source="rear" if rear else "front")
        if k=="count":
            if len(items)!=1:
                return reply("clarify","Count which object?")
            name=items[0]
            if name=="person":
                p=self.frame("/people",now)
                n=sum(confidence(c)>=MIN_CONF for c in p["confidence"])
            else:
                rows=self.frame("/objects",now)["objects"]
                n=sum(confidence(r["confidence"])>=REPORT_CONF and
                      (name in ("object","thing") or canonical(r["name"])==name) for r in rows)
            return reply("answer",f"Visible detections for {name}: {n}",count=n)
        if k=="search":
            if len(items)!=1 or items[0] in ("object","thing","person"):
                return reply("clarify","Name a specific object to search for.")
            self.frame("/objects",now)
            self.task=dict(kind=k,text=text,started=now,topic="/objects",name=items[0],
                           last=None,hits=0,previous=None)
            return self.search(now,True)
        return self.resolve(k,items,text,now)

    def search(self,now,initial=False):
        task=self.task
        msg=self.frame("/objects",now)
        if task["last"]==msg["time"]:
            return
        task["last"]=msg["time"]
        out=self.resolve("locate",[task["name"]],task["text"],now)
        if out["status"]=="uncertain":
            task.update(hits=0,previous=None)
            if task.get("hinted"):
                return
            task["hinted"]=True
            return reply("unconfirmed",out["message"],target=task["name"],hint=out["hint"])
        if out["status"]=="clarify":
            self.task=None
            return out
        if out["status"]=="missing":
            changed=task["hits"]>0
            task.update(hits=0,previous=None)
            if initial or changed:
                return reply("searching","Watching new frames for "+task["name"]+".",
                             target=task["name"],request="scan_viewpoints",
                             deadline=task["started"]+SEARCH_SECONDS)
            return
        obs=out["observation"]
        prev=task["previous"]
        # YOLOe extra results are re-sent between runs with age rounded to 0.1 s.
        # Count only a later estimated observation, not repeated cache broadcasts.
        if prev and obs["age"]>0 and obs["estimated_seen_time"]<=prev["estimated_seen_time"]+.12:
            return
        if prev and (abs(obs["meters"]-prev["meters"])>.45 or abs(obs["degrees"]-prev["degrees"])>15):
            task["hits"]=0
        task["hits"]+=1
        task["previous"]=obs
        if task["hits"]>=CONFIRM_FRAMES:
            self.task=None
            out["status"]="found"
            return out
        return reply("confirming","Checking another frame.",target=task["name"])

    def advance(self,topic,now):
        t=self.task
        if not t:
            return
        if topic=="/back/objects" and t["kind"]=="search":
            rows=self.frame(topic,now)["objects"]
            if any(r["name"]==t["name"] and r["confidence"]>=REPORT_CONF for r in rows):
                if now-t.get("last_hint",-math.inf)<2:
                    return
                t["last_hint"]=now
                return reply("rear_hint","Possible rear match. Need a front depth measurement.",target=t["name"])
        if topic!=t["topic"]:
            return
        if t["kind"]=="search":
            return self.search(now)
        r=self.people(now,t["text"],t["target"])
        if r["status"]!="tracking":
            self.task=None
            return r
        old=t["previous"]
        new=r["observation"]
        dt=new["time"]-old["time"]
        if dt<=0:
            return
        jump=math.dist(point(old["meters"],old["degrees"]),point(new["meters"],new["degrees"]))
        if jump>.20+2.5*dt:
            return self.end("lost","Sudden track jump. Reselect the person.")
        t["previous"]=new
        return r

    def event(self,topic,data,now):
        old=self.task
        try:
            expired=self.watchdog(now)
            if isinstance(data,str):
                data=json.loads(data)
            if topic=="/voice_command":
                out=self.begin(data,now)
            elif topic=="tick":
                out=expired
            else:
                if topic in self.frames and isinstance(data,dict) and num(data["time"])<=self.frames[topic]["time"]:
                    return expired
                self.update(topic,data,now)
                out=expired or self.advance(topic,now)
        except (KeyError,TypeError,ValueError,AttributeError,OverflowError,RecursionError) as e:
            self.frames.pop(topic,None)
            if self.task and topic in FEEDS and topic!=self.task["topic"]:
                out=reply("invalid",f"{topic} rejected: {e}")
            else:
                out=self.end("invalid","Input rejected: "+str(e))
        if out:
            if "observation" in out:
                out["observation"]["coordinates"]="front_camera_horizontal"
            if old and old is not self.task:
                out["ended_task_id"]=old["id"]
            if self.task:
                self.task.setdefault("id",self.serial)
            out.update(time=now,active=self.task["kind"] if self.task else None,
                       task_id=self.task["id"] if self.task else None,preview_only=True)
            if out.get("status")=="found":
                out["message"]="Found it. "+out["message"]
            should_reply=(topic=="/voice_command" and out["status"]!="ignored" or
                          out["status"] in ("found","timeout","lost","canceled","clarify"))
            if should_reply:
                if out.get("intent")!="repeat":
                    self.last_reply=out["message"]
                if not self.muted:
                    out["reply"]=out["message"]
            if "intent" not in out and old:
                out["intent"]=old["kind"]
            return out

class Speech:
    """One nonblocking local utterance at a time. No shell or speech on sensor ticks."""
    def __init__(self):
        self.child=None
        self.exe=None
    def enable(self):
        self.exe=shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            print("No eSpeak executable. Using text replies.",file=sys.stderr)
    def cancel(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=.15)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
    def handle(self,out):
        if not self.exe:
            return
        if out.get("intent") in ("quiet","stop"):
            self.cancel()
        if out.get("reply"):
            self.cancel()
            try:
                self.child=subprocess.Popen([self.exe,"--stdin"],stdin=subprocess.PIPE)
                self.child.stdin.write(out["reply"][:400].encode())
                self.child.stdin.close()
            except OSError as e:
                print("Speech unavailable:",e,file=sys.stderr)
SPEAKER=Speech()

def display(out, *, raw=False):
    if out:
        SPEAKER.handle(out)
        if raw or SHOW_JSON:
            print(json.dumps(out,ensure_ascii=False,allow_nan=False),flush=True)
        elif out.get("reply") or out["status"]!="tracking":
            print("D.U.M.E.  "+out["message"])
            print("         ["+out.get("intent","input")+" / "+out["status"]+"]")

def person(t,ids=(3,),angles=(20,),depths=(2.1,)):
    return dict(time=t,count=len(ids),ids=list(ids),confidence=[.94]*len(ids),
                where=[""]*len(ids),degrees=list(angles),meters=list(depths))

def obj(name="bottle",a=19,d=1.94,c=.93):
    return dict(name=name,degrees=a,meters=d,confidence=c)

def voice(t,text):
    return dict(time=t,text=text,action="unknown",place="",confidence=.95)

HELP="""
Try hi, how are you, tell me a joke, another one, repeat, pause, resume,
check sensors, who is nearby, what time is it, what can you do.
Practice scene only. Time advances on input. No ROS traffic.
  :scene              print the current detections
  :next               switch to another simulated camera view
  :scan               check all three mock views during a search
  :show phone -15 1.6 add an object (name, degrees, metres)
  :hide phone         remove all phones from view
  :empty              no objects visible
  :people 3 7         set visible person IDs (use :people alone to clear)
  :wait 46            simulate missing feeds for 46 seconds
  :reset              restart the scenario
  :quit               exit
Try find my phone, then :next. Try follow me, then :people 7.
Try what am I holding, where is the chair, go to the nearest bottle,
how many chairs are there, what do you see, stop, status, turn around.
"""

def views():
    return [[obj(),obj("chair",-12,1.8)],[obj("cell phone",-25,1.2),obj("table",10,2.4)],
                      [obj("chair",22,2.5),obj("chair",-20,3.1),obj("book",19,2)]]

def debug():
    print(HELP)
    engine=Engine()
    t=100.
    rows=[obj(),obj("chair",-12,1.8)]
    ids=[3]
    view=0
    while True:
        try:
            line=input("DUME > ").strip()
        except (EOFError,KeyboardInterrupt):
            break
        if not line:
            continue
        if line in (":quit","quit","exit"):
            break
        try:
            t+=.15
            if line==":help":
                print(HELP)
                continue
            if line==":scan":
                if not engine.task or engine.task["kind"]!="search":
                    print("Start a search first. Example: find my phone")
                    continue
                for _ in range(3):
                    view=(view+1)%3
                    rows=views()[view]
                    print("Scanning view",view,[r["name"] for r in rows])
                    for _ in range(2):
                        t+=.1
                        display(engine.event("/objects",dict(time=t,objects=rows),t))
                    if not engine.task:
                        break
                if engine.task:
                    print("No match in the mock views. Use :show NAME DEGREES METRES or stop.")
                continue
            if line==":reset":
                engine=Engine()
                rows=[obj(),obj("chair",-12,1.8)]
                ids=[3]
                view=0
            elif line==":scene":
                print(rows,ids)
            elif line==":next":
                view=(view+1)%3
                rows=views()[view]
                print("Visible:",[r["name"] for r in rows])
            elif line.startswith(":show "):
                name,a,d=line[6:].rsplit(maxsplit=2)
                row=obj(name,num(float(a)),num(float(d)))
                measure(row)
                rows.append(row)
            elif line.startswith(":hide "):
                rows=[r for r in rows if canonical(r["name"])!=canonical(line[6:])]
            elif line==":empty":
                rows=[]
            elif line.split()[0]==":people":
                ids=list(map(int,line.split()[1:]))
            elif line.startswith(":wait "):
                t+=max(0,num(float(line[6:])))
                display(engine.event("tick",None,t))
                continue
            elif line.startswith(":"):
                print(HELP)
                continue
            for i in range(2):
                t+=.1
                display(engine.event("/back/people",person(t,[1001],[-163],[None]),t))
                display(engine.event("/back/objects",dict(time=t,objects=[obj("backpack",180,None)]),t))
                display(engine.event("/people",person(t,ids,[20-30*j for j in range(len(ids))],
                                                       [2.1]*len(ids)),t))
                display(engine.event("/objects",dict(time=t,objects=list(rows)),t))
                if i==0 and not line.startswith(":"):
                    display(engine.event("/voice_command",voice(t,line),t))
        except (ValueError,OverflowError) as e:
            print("Check the input:",e)

def ros(typed=False,monitor=False):
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
    except ImportError:
        sys.exit("Source the ROS 2 environment first. Need rclpy and std_msgs.")
    import select
    rclpy.init(args=[])
    node=rclpy.create_node("dume_feed_monitor" if monitor else "dume_voice")
    engine=Engine()
    if not monitor:
        pub=node.create_publisher(String,"/dume/intent",10)
        spoken=node.create_publisher(String,"/dume/reply",10)
    now=lambda:node.get_clock().now().nanoseconds*1e-9
    seen={}
    def receive(topic,msg=None):
        t=now()
        if monitor:
            try:
                packet=json.loads(msg.data)
                stamp=num(packet["time"])
                count=(len(packet["objects"]) if topic.endswith("objects") else
                       packet["count"] if topic.endswith("people") else packet["action"])
                seen[topic]=(stamp,count)
            except (ValueError,KeyError,TypeError,OverflowError):
                seen[topic]=None
            return
        result=engine.event(topic,msg.data if msg else None,t)
        if result:
            pub.publish(String(data=json.dumps(result,allow_nan=False)))
            if result.get("reply"):
                spoken.publish(String(data=result["reply"]))
            if result.get("status")!="tracking" or result.get("reply") or SHOW_JSON:
                display(result,raw=SHOW_JSON)
    topics=list(FEEDS)
    if not typed:
        topics.append("/voice_command")
    for topic in topics:
        # Producer uses reliable String publishers. Limit queued frames to latest.
        qos=10 if topic=="/voice_command" else QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(String,topic,lambda m,k=topic:receive(k,m),qos)
    def report():
        t=now()
        for k in topics:
            state=seen.get(k)
            print(k,"publishers",node.count_publishers(k),
                  ("waiting" if k not in seen else "invalid JSON or fields") if state is None else
                  f"last count/action {state[1]}, age {t-state[0]:.2f}s",flush=True)
    if monitor:
        node.create_timer(1.,report)
    else:
        node.create_timer(.1,lambda:receive("tick"))
    print("Live subscriptions:",", ".join(topics))
    if not monitor:
        print("Preview only. Outputs /dume/intent and /dume/reply")
    try:
        if typed:
            print("Type a command then press Enter. Type :quit to leave.")
            while rclpy.ok():
                rclpy.spin_once(node,timeout_sec=.04)
                if select.select([sys.stdin],[],[],0)[0]:
                    line=sys.stdin.readline()
                    if not line or line.strip()==":quit":
                        break
                    receive("/voice_command",String(data=json.dumps(
                        dict(time=now(),text=line.strip(),confidence=1.,action="typed",place=None))))
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

def tests():
    # Regression suite, NOT a measure of real-world speech accuracy.
    n=0
    def check(condition,what):
        nonlocal n
        if not condition:
            raise AssertionError(what)
        n+=1
    all_examples=set(examples())
    errors=[(k,s,classify(s)[0]) for k,s in sorted(all_examples) if classify(s)[0]!=k]
    check(not errors,errors[:10])
    print(len(all_examples),"catalogue phrases passed.")
    # Compare the actual preprocessed input including extraction and all modifiers.
    variations=0
    for _,phrase in sorted(all_examples):
        baseline=clean(phrase)
        tokens=phrase.split()
        for j in range(len(tokens)+1):
            polite=" ".join(tokens[:j]+["Please,"]+tokens[j:])
            check(clean(polite)==baseline,polite)
            variations+=1
    print(variations,"please normalizations passed.")
    probes={
        "follow":["hey dummy follow me please","follow person 17","follow id 12","can you follow the person on my right"],
        "approach":["take me to my cell phone","go to the closest water bottle",
                    "go to the rightmost chair","drive to the fridge please"],
        "search":["find my cellphone","could you find my glasses please","search for the nearest bottle",
                  "look everywhere for my keys","look for a backpack"],
        "locate":["where's my mobile phone","how far away is my chair","where is that table"],
        "count":["how many people","how many chairs do you see"],
        "holding":["what is person 42 holding","what am i holding in my hand"],
        "stop":["hey dummy stop","cancel search please","please stop the wheelchair"],
        "list":["what is on the left","what's behind me"],
        "turn":["turn left please"],"come":["come to person 7"],"room":["go to the living room"],
        "unknown":["do not follow me","never go to the chair","go to the chair and turn right",
                   "dont search for my keys","go to the blue chair","go to the chair next to the table"]}
    for label,phrases in probes.items():
        for text in phrases:
            actual=classify(clean(text))[0]
            check(actual==label,(text,label,actual))
    print(sum(map(len,probes.values())),"additional intent checks passed.")
    before=n
    t=100.
    s=Engine()
    def push(topic,**kw):
        nonlocal t
        t+=.02
        return s.event(topic,dict(kw,time=t),t)
    def objects(*rows):
        return push("/objects",objects=list(rows))
    def command(text,c=.94):
        return push("/voice_command",text=text,confidence=c,action="unknown",place="")
    def people(ids=(3,),a=(20,),d=(2.1,)):
        nonlocal t
        t+=.02
        return s.event("/people",person(t,ids,a,d),t)
    objects(obj(),obj("chair",-12,1.8))
    people()
    check(command("What is this that I'm holding?").get("object")=="bottle","holding")
    check(command("go to the water bottle")["status"]=="target_preview","approach")
    check(command("find my phone")["status"]=="searching","absent")
    check(push("/back/objects",objects=[obj("cell phone",180,None)])["status"]=="rear_hint","rear")
    check(command("what is behind me")["objects"]==["phone"],"rear list")
    phone=obj("cell phone",15,1.2)
    check(objects(phone)["status"]=="confirming","first hit")
    check(s.event("/objects",dict(time=t,objects=[phone]),t) is None,"duplicate")
    check(objects()["status"]=="searching","reset hit")
    check(objects(phone)["status"]=="confirming","consecutive")
    check(objects(phone)["status"]=="found" and s.task is None,"confirmed")
    check(command("find my wallet")["status"]=="searching","new task")
    check(command("stop")["status"]=="stopped" and s.task is None,"stop")
    check(objects(obj("wallet")) is None,"no auto restart")
    check(command("go to the bottle")["status"]=="missing","no memory")
    people()
    check(command("follow me")["person_id"]==3,"single")
    check(people((7,3),(-12,21),(2.,2.1))["person_id"]==3,"array order")
    check(people((7,))["status"]=="lost" and not s.task,"loss")
    people((3,7),(15,-15),(2.,2.))
    check(command("follow me")["status"]=="clarify","ambiguity")
    check(command("follow the person on my right")["person_id"]==7,"right")
    check(people((7,),(25,),(4.,))["status"]=="lost","jump")
    check(command("follow person 7")["status"]=="tracking","explicit")
    check(people((7,),(25,),(None,))["status"]=="invalid" and not s.task,"bad depth")
    objects(obj("chair",10,2),obj("chair",-10,3))
    check(command("go to the chair")["status"]=="clarify","multiple")
    check(command("go to the nearest chair")["observation"]["meters"]==2,"nearest")
    check(command("how many chairs are there")["count"]==2,"count")
    check(command("what do you see on the left")["objects"]==["chair"],"left")
    check(command("find my keys")["status"]=="searching","search")
    check(s.event("tick",None,t+1)["status"]=="lost" and not s.task,"stale")
    t+=2
    objects()
    command("find my phone")
    for j in range(89):
        t+=.48
        objects()
    t+=.52
    check(s.event("tick",None,t)["status"]=="timeout" and not s.task,"deadline")
    check(command("go to the chair",.2)["status"]=="uncertain","bad speech")
    check(s.event("/people","{",t)["status"]=="invalid","invalid JSON")
    check(s.event("/voice_command",voice(t-9,"follow me"),t)["status"]=="ignored","stale command")
    check(s.event("/voice_command",voice(t-9,"stop"),t)["status"]=="stopped","old stop")
    check(s.event("/voice_command",voice(t-1,"go to the chair"),t)["status"]=="ignored","stop barrier")
    people()
    check(command("follow me")["active"]=="follow","follow resumed explicitly")
    check(command("go to the kitchen")["status"]=="room_request" and not s.task,"replacement")
    print(n-before,"stream and scene checks passed.")

    before=n
    for phrase in ("go to the water bottle","take me to the nearest chair","find my cell phone",
                   "follow person 3","stop following me","where is the phone","turn left",
                   "go to the living room","what am i holding","do not follow me","pause","resume"):
        baseline=classify(phrase)
        w=phrase.split()
        for j in range(len(w)+1):
            check(classify("Hey Dummy, "+" ".join(w[:j]+["PLEASE,"]+w[j:]))==baseline,phrase)
    print(n-before,"word-position checks passed.")
    before=n
    for text in ("Hi","Hey Dummy, hi!","good morning","hello","hi there"):
        check(command(text)["intent"]=="greeting",text)
    check(command("how are you?")["intent"]=="chat","conversation")
    check(command("what can you do")["intent"]=="help","help")
    check(command("What is your name?")["intent"]=="identity","identity")
    check(command("what is the date")["intent"]=="clock","date")
    check(command("what is your battery level")["status"]=="unsupported","battery")
    check(command("go to the charger")["status"]=="unsupported","dock")
    jokes=[command("please tell me a joke")["reply"]]
    for _ in range(len(JOKES)-1):
        jokes.append(command("another one")["reply"])
    check(len(set(jokes))==len(JOKES),"no joke repeats before exhaustion")
    check(command("say that again")["reply"]==jokes[-1],"repeat")
    check("reply" not in command("mute"),"mute")
    check("reply" not in command("hello"),"quiet")
    check("reply" in command("unmute"),"unmute")
    objects(obj())
    people()
    check(command("check sensors")["recent"]["/objects"],"feed")
    check(command("who is nearby")["visible_ids"]==[3],"people")
    check(command("find my phone")["active"]=="search","request")
    for text in ("hi","thanks","tell me a joke","what are you doing"):
        check(command(text)["active"]=="search",text)
    check(command("pause")["status"]=="paused","pause")
    check(objects(phone) is None,"no action while paused")
    check(command("resume")["status"]=="confirming","recheck")
    check(objects(phone)["status"]=="found","found")
    people()
    command("follow me")
    check(command("pause")["active"] is None,"pause follow")
    check(command("resume")["active"] is None,"no blind resume")
    objects()
    command("find my bottle")
    command("pause")
    command("stop")
    check(command("resume")["active"] is None,"stop clears pause")
    objects(obj(),obj("chair",-12,1.8))
    check(command("go please to the water please bottle")["observation"]["name"]=="bottle","split alias")
    check(command("please do not go to the chair")["status"]!="target_preview","negation")
    print(n-before,"additional chat and control checks passed.")

    before=n
    for label,canonical_name in CAMERA_NAMES.items():
        for prefix,action in (("can you find my ","search"),("go to the ","approach"),
                              ("where is my ","locate")):
            intent,_,items,_=classify(prefix+label)
            check(intent==action and items==[canonical_name],(label,intent,items))
    objects(dict(obj("can",3,2.4,.52),age=.2,about=True))
    result=command("where is the can")
    check(result["status"]=="uncertain" and "observation" not in result,"support surface")
    objects(dict(obj("can",3,2.4,.98),age=.2,about=True))
    check("observation" not in command("go to the can"),"high-scoring approximate depth")
    objects(dict(obj("can",3,2.4,.98),age=.8,about=True))
    check(command("where is the can")["status"]=="missing","stale cached item")
    objects(obj("phone",10,None))
    check(command("find my phone")["status"]=="unconfirmed","no range")
    check(objects(dict(obj("phone"),age=.1))["status"]=="confirming","cache hit")
    t+=.08
    check(objects(dict(obj("phone"),age=.2)) is None,"same cached object")
    t+=.25
    check(objects(dict(obj("phone"),age=.1))["status"]=="found","fresh second observation")
    push("/back/people",count=1,ids=[1001],confidence=[.85],degrees=[-170],meters=[None])
    check(command("Who is behind me?")["people"][0]["meters"] is None,"rear")
    check(command("where is person 1001")["source"]=="/back/people","rear ID")
    check(command("go to the washroom")["place"]=="washroom","washroom")
    objects(obj("cell phone",20,1.2))
    r=push("/voice_command",action="unknown",place=None,text="find my phone",confidence=.9)
    check(r["status"]=="confirming" and r["upstream_action"]=="unknown","voice fallback")
    command("stop")
    print(n-before,"perception adapter checks passed.")

def main():
    global MODEL
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode=parser.add_mutually_exclusive_group()
    for flag in ("debug","ros","ros-typed","monitor","test","examples","jsonl"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--speak",action="store_true",help="optional local eSpeak audio")
    parser.add_argument("--retrain",action="store_true",help="refit in memory with current templates")
    a=parser.parse_args()
    if a.retrain:
        MODEL=IntentModel()
    if (SPEAK or a.speak) and not (a.test or a.examples):
        SPEAKER.enable()
    if a.examples:
        for k,s in sorted(set(examples())):
            print(k,s,sep="\t")
        return
    if a.jsonl:
        # Each line: {"topic":"/objects","data":{"time":...,"objects":[...]}}
        engine=Engine()
        for line in sys.stdin:
            try:
                event=json.loads(line)
                display(engine.event(event["topic"],event["data"],time.time()),raw=True)
            except (ValueError,KeyError,TypeError) as e:
                print("Invalid line:",e,file=sys.stderr)
        return
    print(f"Model trained on {MODEL.size} synthetic patterns. No motion output.")
    if a.test:
        tests()
    elif a.ros or a.ros_typed or a.monitor or (not DEBUG and not a.debug):
        ros(a.ros_typed,a.monitor)
    else:
        debug()

# Pretrained averaged-perceptron feature weights, zlib-compressed JSON.
WEIGHTS = """
eNrsvdtuHEe2LforRGM9uom4R2T9ygF6g6ZoS8eSqE1Rru3dOP9+xoh7RBazSiyWKNkyhIVeTDIzLjNmzOsY/49ZXPjlv//6dfef
q9ubj7d37/+1+++/Pj/ef/rXTlwv/E86qZawBCHNL/+6+fTp4f7m9u2/dv9eP/7/fsF70luuHt/enfumx5vPf1z9zxlv+QV/ePP4
5XP806CEC9YruVgddPjlX78/3N09vvv4e/rT6XEawNu7Kw7ivInc7rAi7RUK31qU10Lqxdol2OENeGqM1tZIraUMTvlf/vX+/vbm
Eauprxelg5dSBKO8ch7PPt3df3p/97/effztPn/fe7cIaxV+0UuFz7+9ecyP7CLxwAmtlV/wx18+fv7y6dP9w+Pdm/wbUnlvxaIX
bSzndotv/5EXSAfjnAzaehP8kiZ21tqM26MxayGF11Z7LTHrd5/LuJ3DaDB6hXkFTOnt3fv8Pfxu8NbrIKxbjm/pLaWzjVjGrViC
9GYJzgYRhhHL+GlskvT5d3751/97/8cd/1AIJbXQQthFGGPdL//67f79+/t9/LLAhxfhsYkWQ/TCtT3EsMzijRXahIDXK67C3c0D
P4hnLjgj8H+D80YGrMLjl4ePfCKwaU7LBXu/4Fe0g9h8uvny+S49xMJAZiASGisYsP+TZIhrPMKumcUa7bGP+IWH+/sPZV+s1HiD
gWAFgXV8uPv85UMa7YLNxiPnMTRLaXy4+3SXJQqLAGmTGFvegwMyJfBj7IFWWAi7xDfc3qd3Y0oCXzZKGe2wD77sLBbeBglZMVJ6
AZl1vRgbvssoIwxey08WKfr3AYlIUsShGoefSec05CIobWZpwdJaKZzAqcMaY+k/Y55/xDXwC+aPby5S4mzi0W83t3kwAT9yosot
5//Hx/v9x/TUe2msXrwSIQjNnf74+f4hCjxWxRkfpHI4x0ZAqm8+3kPhPKS/5GZI/Dl2HauPiby9f/+mjNXhaAfljQoBb7BJyQyq
e1vJULB1PsdKeWHNhpqIL4dKH44NpEI6DMFhblGGX0uF/e8v7+4eOaTgHaTQuMV5ZeNfnaPdxn0MEEa5qKAxJZwQF5cEF8OL6D6s
JiRWahwwCX1h1LbuO67i5psX74QyMuXfJAkQH0zeuizGYVBHGjqqnE4XdFNy4lo6HDLotgBJdUra0DY5agb8epMAG3w3KSkpnFlT
mWVR3Wqra5w+ifkEAZWjVaiKCjpXLlykAL2LpRJVk6TlxROFcyoVTpwsipojwaG20gooDQVht516i38oME5MVHnpMBho3Lc3H//A
vizXioKEsUAyDMT17t9Uq/UI8w7w2ngoexwmyKypGjkuAOYNqXGKCp1HmXJ8/+Vj1pz4aYAMGhxSKFel18fASMeLkNfM4iH0k0Bj
oRxUHFSqNQZiIH2VZ2wq36swPnwCCrqXGgqE9G1PdbtjoKENTq4UCisVpC7qmPrCQWdi2aFcoZpd6LQV1gH7bB2WQoVFY7XqgaVo
49jka8UYDPG3dx/f/K9Pdw+f79PRwkZjLB6y54yRiqrk9/v7N7/+lbcn4HBE+fJ4w7KMyj54aEivFyyRwX1a9XK8nqHP1aJwLKAx
/Kg/FR4ILB+0i8cK+qrr+VLINaYBsV6iCv3lX+/e3H18fPf4V3yxX0S80m2wwmNoOHH73Ww4v6z23e8eX8rOemFds399XYOjJAMV
u/C4N4LFzrrXUTXZkMJ3cGVD/hwPwsU0zdepEgNjwsEOXbC+ktbUoEpwKRtoR9pZTkG+9ZYmqUYnllvhLo82LGyAlTnl0mSwd1rx
5D9Ly5ytLtrBCl430aOl1hlxmKSo01fnKIvRiAtU/dU+HlQJHssFtjPUiIJpCmmLLud/rv6654kaFDb+CxoyAm3qhAoHjnv/OL7n
zZc3d8l3Ht9kFeQWxqPwMo13601NRKMB7SGCBipXGUwJWip+6K/7K35r/BJVHJQy7DuRDHV98peSoQZPx9T/olWDj1x8Nre71Uwu
8JX97s23+cwsSRqGLF4CKZcimmZHv7E2zaEFcG1BXQYl/bK5bdPRFLjpoGPg5i3CuSzs2R0vxhpd22qohXTd82bJg8OVCYXjFkiU
6u8HHPrQGSCDsEVVhA/iiCu4LNbYdutQe2JIAed/ganloBqpW6umohdqovEfve5jHveZDjW9XoHLV0aNIxQv7gO+UR870OVewhUB
pQf3R+bNVb1axTjg+dT/jnjMnRWvHa3Q7DALCsxwcVCHYc1h6GAlpHa6WjLcE+egNnGrWgedql/AaeY9yBtZQkiW6Kwdc5qbbWMg
I/ANsfoCJpkdlLjCVWPTbURvvEQxoYm/NOE8FPI5QTgPR4OGY8fQDha/vtiqwS5ikACnUcHMpwf6fPG8dEAobqzCSQwCNxqUgWuh
HtqWcARgbGHbaUbUQA9OPK5syIFcdLRsTpLNZKEx9OAXhhO8OxB5ouWN0UOneqNx17o+HCQZb9TZVtgO6XQ2BJZVQE9rs8BQNWcF
dJ4WwKPBnl93v335+PGvdL8X8YQ5oeHudKphQzzTlBipwVTwhaxy1kYcTqGDwpY4/ym61x1UHHwG4yAKsBK5A9X9wkg9LpLkKUD8
4pg/3/x19Rny8Pg2vr+MHIPAkvg6Qe23D9Yp+wRNCNc4BDgbUKfp6+XLV3Ht2vdxK2pqOWyehhm82FM+v57ikc9Dl1xhAYYNg3aE
ohM6bW7Y/G45ZHBayk9lYFDST05GwDQgiNLAKjXtnAUY6zAsFJSxDq7zlQ8tZBFN/BnkUuOIKCgf3Nz26Vl2yjZQzCHS2UxX0bLC
4g97Dm8G8iogRM4eEdY0UiwYRBT+bAnGH0pghOCgecpdb+slGI18XH3WY+7YMt3b4vQh4RYtRTtBFdv5TjIYpSmZALu52bc8nd/8
ZKZF4p2Nv6xeOk20QQ0tuDXxC7iPHBZjOXaiVwusoqMMBQ9NZEPKAuFUjXKNxaqqzvxSowNYZejFJElw8+Nl1i46usy43quj5cLa
Bob5auvjer/DS8XADfxrOOvOKF6g3U2BpcXZToaxsqLXYhRwyCCuZoHrCVeK6mJXeJ3PjiQ3yA8WJ91/bBxOB0SOYZTuhrS4NmHK
OdpGmvqkix3ghTCRMQNmGlSfAYNVBz2CSzsIXIkL7eci+DDtIb3JtsXxVacIfg6Mp2cYKv1+SbEJ5xyK7r7jVlgYzjD5A2MT462F
6xabXJM+bm3KMs0CUVPYSJisS/K/hpshGgCOZy8FrHqLi/a+aCZOqBOm+oFZZGmJQNZghfZ+SEzpjSc5WT3RZsJ0iyGC0wp7dnAV
JNYDiyjw98Fy1drumdmgGAxArDKeQRUyOCb8KCsQonYN6G4R1TVk1rpiTggzBxENXKQSXYd52Mm85vKrLjZqe/WBK4TnBSJs8Zfe
NdUtr6HIsHAwV2Gswc7r7HmBQ69Dl4B0q4A0s3JxqMl4932wyOMQwp5XWAssxmBJQL4xTYF9VtrCeWHcp8vMLDi2LtT829Z1MERq
F027ivk6r3T0ZptDhMXBz7u7a44zMSaIQwrZToGqIe2JexDyE61f6I2gRhdFS0WFDzsRikP3aUQ4RMoUL1TbA96d5KDhOtOQhrTF
I/GBUv0PuTgHw+y7N2lvd1Gv/7cFgLHMVjEGjJsjhZVPcxIZGocmwElnGFzE8pR0aeCw8izjMsynUq9yCZap63S3uQNby3DPuAXJ
gcyZViiBGoHsPUijBDMYQcLfEXAPx7AJ4yXQ7hpurcOYwmSEOuijYPK1Oty3mHsVlWUs5oDmgP6FgZEcz7Kj8hqfgkjCpU1OZ1UB
CuKHQ4obAuoTP1e9C8tAcrNTThDbQUwwbdxpuvqlcbdfwn6Ht8F4uuq9neP2O1PQUKqm3+dvbL9/5sL2NzNG6MrlY7YjdaNIMgwJ
HbNgYBCyoLihXVIGlg/GFPNmOILcme6YwB6AmViLA34o8YH3OYgPk4gwwnM4wfQr2GdWcAdNKyivlYI9quMFEG+CzmxgQshx9ctV
26f4WKKDa6se6zEbpiA82Bdc7U7q6bg7TKau7SBGUC/4/RJa62I+uE9wcWiPD0VjbMuefZ612q15jCTB7LM1OnimMduFQWnIeroe
WVOeaMt++fjtvcCuoG6Vzd1I9J5zBw5RUroxgeHGnEoL3Ic6Tyw93ghtIbIVPdrJ8FqNgkhkU7mTQJpVqku0MVpZjfoYXMMSCTi1
Ep4tY83VoI2GGP5Q4AWqL8T7NwSeSVeMFh6jg58y56gkzhij2znbEcrFKWk/41wW/Si7KDzOq4vFCD7Qm3VdgZI0EB0MH4axWSi9
Xbg1sCgKMobNiCZjX7WKE47PWTrPculNagj7omuOVbd7RDLZgp+oEu45YGpKSk3nispeCPQ1fSosagyb6hjlrWYs1BqWJUejcU/Y
IRltLCvtchEWxHbMU1El5tJGuApwdH0TdeoK2dI0QxRUXTvoClxTTOIqdSgwAS3t4D9A6AK045RWsbSRXKB5FsbCBiamqKeiiQOF
pHtxh01cKxCd7i9j0TtDvaaR1/A84RSUAIsMYwAGawBBxSOsIDxRJoft2v1gkIWpjuYyNodIMD/oBFbICt550cZsmgy3gqfzpyS2
VrilFKhcKJNxSl1r/MuFF6pbMGNrhF3lNw8lQX642tdnFbZu5TtOzrZhReFCSwGvwwlWe/xzKl/3uymg/937jft/siex3x3OAf19
wxr73ZxIhu6XtS5Umte0kFh4l+54mEBQFcypv5KJhNnjajGMsXqNP2KE8TQbCeIMq9tjpzHS8DI2Ek0kWCqK5znFMnoRgLlioU+X
cvbONYJWggsJWmrxHGtWmjkTZB+Z1EesmWpeuUA/vZS5nGTn4DqBWwz/FYefJ2LyqXBJM4YaUy4Qrm9j6dSsOQv+4UDD5cQw/JSL
x77hv66Yql0iEt+EAxzLd+Es4u2p4APiebV/l7KU5chh2RiowIIZWI+xtrIv9uz9qOr4skg4sCxbFissvv9DLscrr7bXtZy11Coe
fbXG4dFSutrGMBYWu2v8EQ5HFiunmn1A7W2oFvBTqFE3BgGh2OGpwaCA8rctq8aUS/aH8TUzFfhD/LpUSayebUZODt7kkrROT7HW
FEsOIwWKGYentxtimqBWdNgo2511xCJUZyEsxYDq6+2jfR9qBVj1Olko4tjFhQtA42S4ueFEXmvdqpRUumHbLerhwWpc+SlbEg45
Hng85tsM7axYbsxwQiqTpGRdpWhxkQBzDfWiXElnRhW0IQIbG/aU4PXXnYUJB3VnFTQzTOhalHB7P46KwSttuoJke5JgQqFBiGHu
ati70qxrVKHSXasdPDFenJItFBPcqdH2MusdYDcRfwm6CxZRirXdpmhlmRTr9l0YcnCnzAlXjjxcVXgo8L41o3oyoLW1E6WUfcor
LabrF5H62EJ01W0MB8biFQi7WE5bo0nXvbY43vKMfE8D2u/ms/HqYnTuwdjv5gnB0OoMfnr0xSIXdCZ9jSN0/jyb+CxjvTI3OLUr
g/Ye7GmfQ6HDXO11H4ZP/nRpt6Cd7WvuWA65bMmWwV4FF61Pn82x7yM5p171XoP1Rrccg+/sT0blQ632OlBMAfsYHhkusBIyqt0L
ab9gW9QilVb3hRWD169bZ8jRjoiShlhwA9U8QKw66K5ESVPGFzOTNRBVl8B+gS0HfRLNbF9NUM7AQKxqQt0fu0fL5cV4aQmVps2d
/SLXh9iDHiwyLJqRzbRfujaS2DIFKYXRpRbjx/YxAe+tXfpqZYjTsI/mbFpae+SG7lIhMF9pCXf9ooP9CfMTLh4EsjoP8YzsvzPN
GAvl77+8jw0QfVANlpcJTNOmHMsy+IqYbjGbo4s7+oMw7Wo8dGGn0oYTNrp8sNowTVw4MO5kNODaWrAVUXcmeVdbAyGtlqJ1Yhnt
voXlr33df/Om4ClBbUDNKcum4uW4M1W70QJD1XxfirkPXWNT0ald5djY+eVa06/vNxZW+wKfORc6j0XLDBAN4Zy+eQzqSjGWWcR1
dN6YqYBDZLHzqYKvj/AJWQ2DFBkzXdEf+zqgc+GhwOeMS1/Cf5BvgwXqPKEqaYz4SV0Co3a0RdjgSPWavC/Zndhk8y507kSIRTTr
9AJEqxQVxEbD1cGD28de3Npybauy4MCYOMqXhBTjnUjXrg8BatvnJhijcrZln8zUc2Vg1rLBUuYUch9IZki1BhhEqu8qLmXcV9wb
5ShzUfSYdWVeWrHSqBzH4lfi4JZWgp+H9+fh/Xl4f5zD+9v9QwUyykeXViyM8XYcxlLP2ALc+QeDxc7IbKm6lG7o4WPHdothxrLt
0UtgHK2abCPYAkP9tZjGrT0Bec2osK7dzDYZFZSlHJIokzOx+mZwVrYmN2PltGJpt9RwUOzvEKlOGjagGXPwC037pSq6IZKOjTS+
VEu65anYS5zMu8e7DxkrqnopgW5P66k8eTLmGueRlZ3BCAtN3Lkj6tqxNKgl5MfaJYg0Iyc5sOjs4DdAP9paUOSGiBHXDlZsVh5d
mDr+oWxBOL1MUS96I7UZxG0mNqt3wP51jOJAkyV2B5IylYYMihWzh08Khys5SP6ok9MZyo54LwxMSteABygCIuUzNdw1HzoJgNTA
s8kJDeOaF0eRVlBAsro/cg4tY6eo/l3yXmMS8Ein+AYYTKd2cSxkRs4Q3OChSMFSf9cpRsF8f3//xxX0SC+anBl9nZTpTjmkbeEc
5qauJZNpvviLy6pRlB0RDB1In4uJVYlBczjjUNbfenIcFRSNp22aEJxpLHfE9IGwxr6PrQmVAyVjEV5SXPH6m1pSYCMsViRfKCX5
++KeILj1Jec9VMhjCWBgBJwOqPZlSdHwapfgJ2I0II6jEE0ngU2FtfxRtDonqiXKcYso11hrEqP/DoEU2efmzcn6Nj7Fue9OcVW3
NA3Yfmuh6alohogSVzE2F3u43X5T3fY9NEYx9dDhpD2pixl8HY3d2EqDTYAdiUVdIkLH383WldcsG4AUhpJRfAlTN6a5WHAZarPC
T1P3p6n78qbu7W5STYythlTNUrLfZ1iCW3buVOM09t2oUHvFNXVBn2TSRwzJ56m91MA53tcepuRUf/Z8m79bKn092m/cyq2l6hXy
2IDh17ViLMESXYN7D9wz9W48baMNa6hwsHGze5iirUoghmCx4TCLikY4wVzpqjdWzVSbnVZVQ0Ev4vYv9UIc6wkm0C2dnn5nGZnG
+c919pS5V5TzAT+Htquoal+dfwqSubTECkiGq92xQ/Du8W72p2Azse/SCy2dP83AszThLAQAn4ZOGhcR72RtlutaejtvynDmHvON
zQWyZZkE0wimTzZ/R25WX2lCeyl092Q1F2KzJEyJbjG3nLDSysL6RC3z37gDjSEwX2Qn9Hp9KvCKnMWIxog9w4FrdYO4aFUD8dDf
nZsW5Rmuz3jDUZuH2p5ijmj1Lq0ztM2N/bywX6CTquU0SUp9n1tWIZylw/0dsFzgKeLSwjsdzh9U2lQyQ+Ou9tyuYa2np5fTzLND
wO3GCcaIsTvKuhMV9OSf/tyl73OXvryf8xnwEHHsKpaiMD1egobagdoyGr8Fe1K8lJNHI7b1xjK/0Dw5maYEEZDxNzpMWKULolW+
DQbpwI1NYKX8z56Y7JBsM8Ay5lpJweDpi3iAcAHwF7jnHLsDjF6bEmyKrOhBDcEstfng6qkROzu1G1TfBHaGNmN/gw5dke5ie+/Q
GLv4WNif2jXc5dzDWoqaIKUqtpTtAYXxQiNrC2KEeOvdJbhA7O+UudHzZV3E59ewHnMDxTXsGNZRVlyTF3H0ptDdtzbr9LVh+Ymq
ONzuh7PrxLW3kn1MxJ9ng4V5rl33vVpvP04APnXarktjft5GP2+jn7fR934b7Xc/69p+lsb8zBf8cPmC/bcKkasJZ16+WIg8Or+Q
ha7V5e8SJD/Bhd/v3v7M+NRg93737qdb9NMt+lu5Rfvd+1UslTCSeomIADq+/Jmh1M2Y6AXDnidVOX189/vbx8x9UVaWys2zwSga
TNAaM74VlMxS4fdGQh6naOWZ3BgzzwEntRgnHESt9YmjGMZw6DMbY4ie7fyO2EmDFceZSbe9G2FWcLY6ryQIM9iGGODiMp0UvDM5
8iQIy3ayrpB0BLydWW82CHE21EXBB2BzuKJ+So3Van0rwM50S9F5LsNbdL2SmOUicmvPUDRIRDdYKw5HN0D/jR4zjq5cOr3X6slY
0SWJjiyhwbFMB2BkCEvmYaVkrqGZz2XFQtEDjHlRQYa10n6zpnCLYGZT+g54gzDGdIckkDK7v799KamiP4ERRgCA2Nvl/nFClbaQ
pW0FH+WfKFPQd6+mcfe7tbb9thr/P1fvIhtkx3PpbGG9kyoc+LjMrpxY1tY0pEElAxJGxAQ8QkgBayp227oGgCAKwhXY1tW1SfwL
OJtOF5SGARkQQtOOxwopymOxGvz7MgAfK8a6loKILkx/mIloZSvAVCrY/1w6K8qaGfK81V5NZ3slFBn1KMgJFdIvK8pRqASopwyy
5AbL2hO5W1RI/BXlqObN6FlmnJwF1/vs5IGDd5X/HVAp9J8rDImOTspwYOQ1blzR7HDVAJKY3I7oQyJ3go4oJoxDLMUbE04Nfvmw
oqVPNHZBfMSi/fpXv7KR5xiLkFPTUtoj4jhiWxF2LOL1R3D+ZGPFbyQjqzMwFAOwjfBM+CPfKVqSZDGmIRisJFZAroTtMYO2Rtjr
QQalGpzoIUY54aEpG8ZZym9jdn/XqWHQ09QIDZTbWSJKyi9TJqXDdI9Ybr1HSwACHky4tVY6bUdgd0nWkcpa2LvoMdhoZeHx00F3
8c0Oq5EgthPL2MIMSmFt1Ic4Kgq/RFwyNUBBEgwG5xyjio1BZ/AZVsiDaPUEu6TIuO9x5jF81QAYVorBw4YZQcbmeCMsAoPx1iK4
I4QRHVMRri/TwAh6jzcUULh4/+sjrIS9GpcL3iUqA0Lvm/K2xAEpAa4pZK/7cH5INMVQIaOOYncAnqpsDIVB/UfoyQE3sUmhJVxp
NyVlxxuTEeKcizEr6BneCR6aN1GiHJAm7WGERbByTE2YE+WCYsjwfD+dF9j9rdN/ZL2nO+Hvo9L2u9n2IgBsg9HRfsSfCqRJ7Rgu
Ojsi9j/CY8naQfWml7m2hHQTBdx/ounCSuFbHZFgd8sL4k4pKTJJq+lAJ3HOenq3aS3DdTzEjRujg9QQJsCYyXxO/lCih82iA/hh
rzvgsHVIW2ZM2MBjgfZt3VwTtYYgYVaj5NB92plxoIhClBphhjASjBUbOl9ojozBSmN8M0eamgWpYFyGCcG1Ib3AT2ywPLYlj/AN
aKPq6YURJtcSh6r+t2xKYa8waEn2WfzOfQxEjO8I5pNnsrLG/j4nj37Ph/s/oxU/eDAWt11wsgB+2Tkvo3IACpeJHjto6bC4CFEZ
MerXbQ1MEfqCf2eS2Ysz8fnu4erxfhwIAf67qLBRbopcLskxhFziXlHzHuBs8dxGBlvb8IMC175h6E9UPwQLDLH51+hI8ry2TrDU
ruAzZ2xArOFVmsQ4g7SjHYehepkZMKVaTqgwmzOo5v7d58fa99lHeDAyYVNfeayoGUfIfI6Jp4FgyH6IxQXGUnwrffmam5n6z/o+
P9dVDMM2IU90jTgdubFXrZ+OMW1HQGoYG2JFD0QPGhJVURiNrY2xeaGmAxEZzC30O84Q8aq17zvKBfSw0rUE177YGjH61jv6+JAb
qEWJyOerLXx8oSYDhhkyXcsidFjH54k17GzGnOVRaZGGQGjWipGtj9kvWN77EjDozgcUBrOAtQLDjRyhxNGeiJqaHcCOW1Ez6g2M
bGHgqAPLPLLkX9k4zC9rOi8ZpFO6Fr9cSGniK1LC4IjD/ICY10CgMBvc5tmFXetlto6QpYuU3DAo7NhpagzRQ2uR1RE5LMZEYqdv
tTN9BxVjL0RhqCpq6kfqDRizSlyr69j6WkMg8pchZE0Lz1bncgILhvFil/zP9dgHS1+EJ9bla9x2U1KRejGnHhhGgrBsIv6VXiIt
b2fnsQ/dFly1nnGNOTfsXuE97KDiuV7eylJPqEeaAV6fLNjPYUq5jjrBIe3cdnkqhVkM87HEqKTdVe88TuB5qd/7/f18bTGZW6EA
+oxhfAXhJ2SxH6dLa1z+MZwQiOfRaiUP+f6aIIq+8s43TP7oJi+1nMr1eQi22PkKba79KkrPq0Cm3nVyPg5nD8p7RIme9kEwbzLQ
SDYSw9B6uchTkuIz8/UBfSgk97GUfNkh/cITLboYQ59+NQLGeAtQ/NL3PTpWIPQ381e4xdT90JJqKd5p+Lq7Q6VqocUUlAK/vjt4
SBlbyqEj33Df2Q3E8g6bCCX05rWysVFVqgmArUzDQd+8jLqACKSGValSRks35C6zzz8Pw4sdBljGK1tqgPQ31gxgobg5cWdXZvAB
IZ+3AixGKGFYjbGOpksSlJxhDGN66RuANDlITV/YtroxFjr/EQEf8w/N0F6YHdO5WkMpf8RV2KoDSV1Xn+/+brLVV1+uSpIqsioz
IeQxFAaDkRMoKZbKNTCdcIK8nimUK4+X0R/WqkSOhEiO415CKAkopBmkKqxsQ4wcqjNU1bNGpyF4Vce13PgkY4Er/o9KjGZHqBvP
E1i8+Vu4QpFz2hS6hVTJOdQvKIIT1bfaQ+Js4CLHNLrzJ9SPVTIV19PsmjCCExk74Bqd7z4NtQpjcmXrety46IbYf6AtLktCRtnj
QeVVxOL7i7nE6mkY7ZUbzLmxAJqq27Rm4FQ7dyga84PEk/a7AzG5b31tPl9DvfS1ud/9DMpcKCiz380hV6mu8aeM0LdOhD4gYzGp
0HF7dvGY6Mg0Y6ZG/w0bvHTtaBrpYJmOiSUbsM9MQ5Rn14BimkdpGVEcwxh4wLt4fFN8x3bFz7EwutgZrC7t62AD9Hgk9U5nwa3D
75ostD3r+hz6ITGmaFicQ1ExpEYV5EiTOGVb6agQTGlVE8ONVJ8srK6w+rKP668e9YlRIoouPUtbyefKyHnakMtXcoY/hjMK/68z
9Uf2dWFFh2/YpUVZOR10Ia5vTF9EKXUkTKyZ/5m03tBljMzoAkNuBS/3H/v0CkuFPGucC96pnioSJVuuhiNHznVdwFFbk1E0PNWS
yYuYqpm6Lw3T1T0b4tfGAuNymKXD6k/5gL+uHkpBW5c1gsKZAHFmQEBMpObe3LMrLc8tUay1jwsvpsr+ZE6qJPx1d//x6sNfq6mz
B6lmri429bEvKRg4DoWx0q0WhqvBnpkIPhn7pmqejnlA5SQMBS+DGjPF5Bp2mmVqFgcsR7cfWtF6F9th4EPVvji7qhMk12CtAHv2
pJOCo86UOGGm/HeIZXVmYdsqnh3X0jjdaFBUQ3/FGrdt9e4lK2Rj5SHb5krDYlAnFrM+pGLW76rIuTcRoD+xDTZxzPUJBBIe+nrx
HXJ0PK2Pnuzz5C1c1Thv961UhQ9V3Aoo5fJ6JdCl5ZQxbS1qCa08SShgVf81XjNCOPbaMsaKf7NKIu0YI5h4f+pFnbo9ICW4HyO8
NOOcv3ScPLi+esbWHk6LsLU4S6Zcg9v9Xn0bJ1lSjF0MjBPnvOp0Fe4epmmJswuLU48wubi3XM49S+3G6482XuG5FKpri8YrF9+I
ak3fsLaSk0Ea1LULJeCLxQ9Or/0GIYee4YEqFCfU5yJeKULXsC9oQHbENXbkxIHgW9XsRXdUBrdKQlo4dCi3kOFEQRvtmdgFjQXW
vvxzzzVo6B3Acz3UABY5mBSjWMVwPvmeJP8yLV9bSIcOGEJa83FtbT5URg3rx0fSKAFBFEEOXY4tnBg5iVrgh+IH173k46slH+Mv
kIRamjkwdNKlhVhn3p+ldkcQ3t323EkdNxJFUwjZ4D36OCHv9MYP5O32jT/eUbzBRWV/MqNeDYzmyOZiRwE5ZBwy/+OzGkwhrNFC
wgH1hwJ7X3lBdYjfsPCFJ9dpST6dfg/J2PbfA36cfg8Jdje0248H+ZSLSMZa+74I/sIX0Um27n+u9lFZ/LfaQ3iHJZdiwiBY+lQf
3oCRBR5t/II44NpzDNr3zMJjgyccub4KsbsfpAk0X/otG21Ny/rFkmYQHbUoPsW62mwV6jF0tPRqSI+YeIq2MRlmM13cZm1j0dWR
KRoCk5vJte577KUbuXHNmDLHbaLxK0tuzh7kHBufG2qgqg+YiVAhpGnrYFs2tMnK6IKoQnPoYDBRbUdh5w+XYVt6IlvcnywQTdkH
sfTgGOv6xg6wRHTUxpnh9teb2z+yh1FMM/bm42jjYASmmFfhzP5hfMeb+0JlVM2H0EMehak5WC6F34DI8W4SDosVDfDr1BKRaLYd
ho3NqtUdjmWjnfXQIacK8gBUhna7ZoEVhqzZ2IpFMEbT2w6MmPrG6Erzf1DvZII2tQHIzJx5EH3VgFzcgcsP2qhj4MZQU3DjY22R
KirMaGjVXC++uM392qrOj6//fHd39e7jefLAmjfK1XlvoQ68enM/qEGclib48thMj8rGoWPam8eyrn0stRxK7bFrYqnlRLpTfY4B
1IhaEh39cePDyKsua2s4Fr6fKvYFSr+xRnaBLDLc+5hUFl4Pl68iZErlZY8BwbEfjjAUrkc7GuSdNMxelVqyFIncvCoqzQGuuBpV
Tdw4G4gJQ98iFsk29s+xMlz1NeNyc0NXyjWw7TBnSGXvljJmSOYQn+2FAQSEsR0pK57RfNfjNsRe+1zgorqmHlxyNEuSt6SCOeaP
doqCyB8dxE+KNZx+euJ9ygxMaRl0AycrhrrYrjthlAfSd5jO8D/qqx16NNQIwG71pia81BCRduSqYrtMtA7nPOP68bCp2LeIsFGv
lRWVKkv3W2wkZeWhhp6thZ69HEdGPZrgU+n6kUmN9yHMqyUndBmOTITJk+mIo6o5m9bX22Ve6Nr3cFn15STtDfTJWKAYeNzmxCUr
DGsNxCYuyAqXxbIitcBzTEpGsFdftKrVwSKNFzIOksu0wHO/L8QfN66rtLDdTY8j0vUz+q6ZlxkkGAKmFD+MSRSMshaJ6INsYxJn
vgdfr0y82lKQUgI3dqdsmp2tHRGePbmNSswmbGNJbSjFKUco6U13Mb7TrdmIpUPg/bIv4RL26ABHoAgF2RAjuwzy4PXLXHAw3Z0O
YhL9KRt9/K4BH38elhp+G0tCImBkSMTJTKv9Y27PnmMiqEzTnSIuarg6FwXT2/Vu1tGLN1+uPPZs13xC/fMxfTpdeioveLfCsDxJ
QUbfvwMxW75SlW241jRlJbVGPMQM6p7oWf87QlZiPVovrjrVuWaLSnCyR2s8ybs+pAYbi6PoStuFf75v/WLK6oBN3+lWwxbojEhn
hD3FLb+I573fneUhvYRtcsi6OGZR7Xe9RxYNPsXJlX5ze4anv1Ej1CRYEKK5IrTo8NwQQAETDAPqieipRgn92oV27THf8GjsYKhP
hWTDR6xydpr7v9/1vjlWH3dCA5IVx2Sm0z+0TjpnZgW63MXu7QRYCWku8+7RkIjnYqLWj188EmnY/7y0f17aJ1/a+93+VLfm5639
89a+2K3N3MxjlsSu3hUrvHS0r35EpMWOVRhls6pRwnxL8gffy/HTm8cMHVY/Eq5tLiHODfTdNzy7QMWSaAvIuXv8I7f8yPABiJnD
fVVIZ7UZ7hKPH8SyVILOSjGhARGmOlTNHzl3N+IBBbdHX6d7qdW8ztUSlhXrBY1CazsmKHmRZ8ZpF2Tz9QVbFH3CEdA6HKClxYBZ
n9XwecawS8xfTFZNEUYGzVhtLEvjSY/sAzXoXC6TVytQmRkEujMmcK9pk0DhCA0jx6JLM9SiD6W5agJY746TX3obJTzXu97vVgKv
ICoMgDawjxNlJeokXFOsjUiZk01BeT1h+MfuNhVc2a2JD3yCY98Ca48vunnA6N7MLOexDMCYim80hzQ3cd9jEQADnQUbp+Ss+O6r
9MEzx80W+dtpwLSxSwjd+aNA9bVFkLUfYskm8XIEsGyeZl88sgxdTcRRxMcyicsWWFlX8Y2br9Z5CHURxLB1VSHGqNtH8+reTxzx
tNKyhwp7UWl/lkC0EkMhYPQHIboewFqJwpp6WZtUMnndx4lxBJMPbOVN3KhqtMmWIWYs2mG01zQe4drmkn154oBjrRWRKYrHuFnC
9sRMDm0C/LTmbky0PYyj16X1do1pAvmTXIZSV5MKYUft8POEvOgJeUilFBc/IS8icDn8fvNTHi4mD6s77TuXh/3u0EX8faj5/e6g
cePJbdCXFZ0irtxQ4rbUsmt/RF6bQE5dbe6ZEnmC+NCeK2byf8fyzoGhYd06MzyOb0p/fVVuh3Nf9/HLh1/vHlLtWfemwdOfwnmH
PlT7Q4lcQB4nn9rlRu4SBcc3904Kr1b9kSzYh2OS+rX9CnFRXKuAV3dOwhSCxFuVhBexsFtvqktig2IHPttb7czfq5DD6yZHGNKo
rtLy/FycfnFudy+1JIl3yy2torAL7WKq+KPKqzU1Pnsi27WegXXgHnOFihyIEU5ebUGLS1lb2TjsCau9saAJPOjhc79o6loyrr9I
TEEqK1asd1uL1mdR5HC7kShmIRYKycGCWfVwsES5g4ly3YIHgv7ENBD8QbW2F2bnvoOmx498Kxn+ipVmZU5fuB/WKRjYu8ZW3jft
hkoUYT0kThV0zCHfQd+gx0IdBGjqCjP9Net9beQUy4Rbt5AyIrePW7/0JHWJwk706KGdScLy0xxvjYHXKBMQhl4mNIYFkVpa3/6J
MnG4H6DFoBkWzKygSi6b8lKtQMbHTd9wPlT6Kwp9B6nbE65DrLFAtZvHHohAh5FZbIzaEJ+0BVgOtcmrhSBX3ZXftVoZRk5rQXBa
5/cJBu3vsc59yolgcPVoWDUDW8DkhqQ2OIGNLep78IeTLtQp+3f+Fo3G0Y+9RTPth/QZ1jG5HtMu4T43S8FuD9/rQRqDmUzW5IIC
G1L9Fyyln1bB11oFMDAvZl0+d9EuuyJfGRs7sGZYq9NVRVwyrUTlgJFTzrdPLPy8UE/U1p9GD+CnMXuSMRtPG4y/iDQLoXPmLGO2
VXJAkZkOQOqIpftsczZFRj/f/9z6r9/6VLehmmNxMUfmvO2dokrymlemc74AbsnveXtlbLVRkdmAmJ/hm3mpiyPtmq0Q09/n5n75
8OtPa+OrrI39bh24JQH1wkrKcvs/3zHZOBEDnMdiCuVzgos9doEncL3LBi//rhu+Dq3/vOP+Tndcgna4e7ibMIPga2q5pOGpkeCS
9d+25uTWO4U1E/AofUZvmkpZ+8SVt+ucWij0k3Kx/cG3mHgfv5Hm7t+rskt1rXE8en62A5woOEfsbl/Sv8SJclMpY1qNd1iGM67H
ojFPFJpc/m3nGkoB2wBrXBFs3TZt/dMs7ys4EkJEdeCCI2e0JrJFhv/GMfKnVbtmfRy0CYWwidXeibHo5uPVuwm1cLX/m8JR0AlY
ge5DopGybq7un57N9gQxQnr8x+F8jw8TIkHtXW8o46Nsubl5dHhYcQcm6j96zxYnLzOwzt0j48MMGYCzdYVlPGMRc8ZkmpDyrLAn
QEzSbROiiaP2qLDOB+6KwDvEFPAad94xLanvEHD0fAco2LEVQ8B8oYYwyybXSce+GQgmWghJxqpYGTmGvQhWJyCdibZJOUy9LI/s
oN/X6OG59HoNvTMFL6Hqvc8ceEaaCZvLTxjbx1TPVyBeQ+8RlC6DOOa26ruHs0QifTwWWbgOf19NyoowpyWmLr+NIEUVurDNK2Gn
uQiG3lpAFrZkw1TJh+3SsiSvyeAFp88U4OwNWaoXbtQIMMcKbtABnndWmwa8MtODHZWn0s6DZWEth649RqXCJAIn4icVmCn0WI2r
R8cF9LgU7kd2bEnMjwgiW7ZnYHMhXmALZq+6VZZAEBpRhHQtbZixCqmHyQR9TNh64H1BdFeXrb3ZUcYKd9wYazA/zWRrqDgm9iSz
Yr+brw/B+oFqFswABl11dmQ9LFsasFgwyA2mBNWzomFnAZQZbL58fNno0agebLSG0pmPYVBZQQv0soa2kDAUOt9owj1zBtZdIEmx
ZGFbbV2BB2GJtGSNVmIJ/ZmFKRl/PS3ieLyw+ktX7a6nsiUNm6TvvpwcI244VEQ9DqNQ4HsNTinYDqSSOMUt+zGmvYPlkgkIGQuf
Jk4rBs4bl1tEdhubVJ2GoijQDuoA3jJUglXNFZyg4RT9mVZW35egQDdpCLDItfPJtx0stH/DcmV3T0eaNPLJwT4MfZNr34IJOwyq
XOHnRG8Z1TVTCwpjqvrVDqyzwvYwhp3AcEIMmNdusaXxjbEzh2+yDs5yvDzapWQKr2hsFOz5xvr4vwlfZUoa2ZMLRCyPodGMbX5L
lN0oxJus0rXj2EO7wCMTBWN1veEYMmxrgdUzBA/P/YOTTce2Uh59nHYLcZTWfI3j9dXK8chNfJrujE40VEjqqdSLlS+jO+mXvr97
nCs2mdYv1pcOCcatefMx/yp8SD3cY9QIK5sb8dg8nj7x7reCEle+YQgojzUonaubr19FPYQvcqNmJDBcZ53Xvtlge6QVNo6c87p6
99tU4wzjBYrZwRPSDJYcWZvjX3l/91vG+h4+0llJLZwS6fiq4uf/mNBfIQb4BfJkRL03Y7N6NlOVC8DMYQ3oLPI7sUjXR9DHmdGA
RAQNnNQ2sHCY6/hDIvJHUvbpHvNswIwSr2PnfgczG8hVUqtJ9HFI/JHOgBSTCX08+omnwLsdRGB9GsA3b9Hj1Ye7fotUrLDopP20
I0I6E9GAm+yKNIY6PDIqEyx4yImG0FEy+3BCM3c1ZNme2hM4JFqBuysOqp+UjnFV4aoF4TZntTXwo4MblFuilsyduEYX4P+Md3gc
yjjSmzlfYavHTliSn1t8vimAibgBY26F5BNl8Yqg4itZHVK1uCo9CILh6E4tEQhClGizOtLaeBSxOOGKQa5Lr0Gyfp9GwK8hmNVS
i9p13kB5ezYrrEt1UTo14q4bB0HmdR9cALrNxSqyizlBUEbXhTHVBpRuKuwklegkKysEg06U6TZVPp8ZQRv3sNa5+JghzmW0opl2
GEzsLvwVPMOGHTZE10kRyGaSCaqFPIT7YU3nbp/GIPJMeWl+rKM7k7EJ5MxNQYqqrpUhhci+YqGJV6mKlo2w3F+x1OnPg+/8JzUu
NjMxjQHl9MWOU5O4PHuAxMnMw2xmsIjnXXZd94eh0BcTTtjti/Dcay6iUnRGtkpdRVjcV1f5FPaKWxsBRAb8HSa2bQdDk4o17377
KXY/rthNXkYsUHWQnYxEspzoAqSnphqwVr6WcVVRf0mOKitspRvu4tWzLZPsdne6OcZIz0IOr/rfZMkTiCgzmLrFnjCfaiVwFcmQ
slgCuSuhnn9wW8cc0cSw9J6GGJP2/eLPz1Kw5bcfz2Hc774Lg/rrtet+9/7nrf4Dq9f9T/V6XL3GGox3qY57ApiBICTGyNSXawZs
degkls0WhiHTklIw9rvg6Uifoxldwe5GHOWlL6zGMmDhC5/pfOrDVHWyXWNTzXiixqdqhoxW08LCgcAyiY+V+Qs55uqwxWTT9IkP
txUSEDZyycczlwN0EiTEQKZZ0x34QSOVEge1FkRX9AHQji0e+qAppnDA+2E9uBogszfi+YU7sZScDFKOQ+dZEp/4wI5wcW2RanXF
BqybcbnUXi3+ROasCLWncc/kzNNhKA8rRY/W2QOzyUah6uc4FzWtyHcArrPELQghvXq83988vFnRx8+dCU93LSTHO74l8zPOWqRL
MYZVGUj/MFVw4GSWMPHP0/kPOZ2kv3i4n1Xy18ohsYXezNzcmCMzGFhY6SPt8lYDztYBnxK2kCXYNu2sDuIBE0A5ERLdsuqBDHm/
+Ub+NpWkGu5myHUPZgWuCHErlMbKhSbhuPpEH9Z0EyWDJaJf4mdUxY3+Nhfgv2NdEKSgUv6qn4fsOYesdHIRmjPRIEe+rxc4fbc7
KO9RFAwrNATGUNItzz81m8eiFvUQvxfOCY1y6OE5KcD8ezGP10nmOOda/sqAcwZROlubPCYf7u+1Lriov0sVeY4ug83w01z4x5gL
+935psJ+d9jwhf+o6caLXIl+Sr/u+pymepOfLuY/y4j9/R7e1MoBkkowwJPNNr1ygMYYS9puslmyXLBF7maAcqKisyrKEoy8p4Jo
ZV+J13zo5GKis710XRhEaN6RPWm1LKxHbQgJk0TBJrFEzJQxIywPNCoaSW68DAJnBqoFZj1b806ttvjy+ZBPOa7a9pI+I4AUv/7l
89Xv92d9vPo2OSp32osYszOE8I0Vc25m1FjHg9sOK9NXKavvLvS2380rGqsnIeyyoPXP5kffxmC7lkDq56WSDIcjB2TLatk6PIM9
w34uTT6VVLmsRqKVDrl6QBmWsdmga3sz3+DgjdTH0lnf21qjWwlHlJQDJqHHy+1Dud991YGMO4iNyhC6sRGo0d0E6IISzDL2jKN6
cxXjRQX2kXU28LFlvksPpYIMDsjTmLnErGBvGEbl4XGlj3y4+SN3KF32O3x7KgO87He+XKX3X/o7VIBcu7O+1K593CEZhxD+w1jx
tHp2wvhud8PQUvl/q8zVYSogg5uEYXkdiUAHwCTWQPu+8r12G7HGWLlU9JXSSt0JpQHXiMlDY3aKCTacWt3blmsKJxwdERoSLTtA
2/mO9IRkii2gq7OihM5RmUkpHrTNRoCRrZOp2khg46VIdCYbO9GRBOGVISHmy5CpKD7c/PG9SgfG1IamGQBYIjIZ27SCnir2I5WS
yP1HUh5JHa6uF7fUBmUXugp8W4lyIF1jzpsMk3CvhWRjmD2yf/kWjFQKuE9TTTetWFMXSlx3TPfRoZi7ZuB20/uJdZDL3LHEGkmY
/jKTIgzCRsYupUqrcAaF6BXQBVeXlRCavQKR/sSE5TKLsTnb/e771YL73XgXGMycBhSLOq2IrWkjqRb7vnF6Yck7r79qK+DvEQ6W
NEkJqvt19uIbGAz/ueJb7m7fRTvtv/Vsphc2Julw4HPd02Th1DddvXs892XvcpvBM9/RsU/RXVAdVddYW4uFaDfXrCqY41CiqLzM
DfHp08njotUMdRB0/W9MtC4M1Naq5UlYYE3bDCpmfI80ws7Pdjm5gygTrrUuqtBbrSQMM5VRZQYH8mpp+OV+okk0RARPMX2RI7Vf
JTW8JeC9iUg0TDdCT2w0PIspKiOGGG8sFO8gHHr09EUw9lC4H7pITyJIwk9TPbCKfX5JJkiYQ66+2prWua+xJZPoHazhim7mYAfB
T+rjQH03I2851xMxNqeN/RlS2kzFMQqgrS0qml2mE6y1Zr4d/oqCpKjF9OgMrN+Gi50pAQ8gQ7AlzkhR2qOmsisorj5SKAdSMchH
98/OvY5ig6wQmlexT1mQV4TMb2agZoTahbOWShlEpmaAzjhPXdzuoHfOfcW7m8dzX4HnP55uGPM1ivnPQ0gyT2iATw9foQHUtTdk
Mq3djG7qyMOp7Fprmt4iRFAlHjSF4eXu9qwbokcCYS67L8Ub48zj09TH/ULX5n73NXclFV6n0YSaSN+w96LHoBrUayD3Yib3OADC
y1BeQ1dYZfbZVtNBw04BP+t049/xPaU9m2t7fKeeKiJI0fCbnntlN4XIFl/bETt2Bqd1HFwh9HLHL3oWDHUsEukjJpYb21LUKfqY
N28AwlVFpqUYY3uJGFqNTqSgZAstwlPWPW/HZmixz6QKIjEtfbvs8wKPoz7CvY6Nz7WqB7rKtI2cr4m4JZwWlWR2FnZ2rUSz5pSY
43ZYcYV+5PpMl3VnBR4TOBI/seZ3G+u6N8u+05ve33+++/xYKwL7lmcvpZIB9ytWx1k9VcUGR3iGGsZRY7E9KW6kLlSfU8msY9d2
Fm11iLsF5gjbrHC5KyJ2J8YVzHduyYOYwQJwoaEsrJwz3AOiEkev7B5GijEL2FMiapZD7WWS5BuVa7HX5zjnC/++Zt5y8x2bB8di
fRWTdPDpFaaO9TD2QjX5tfkvb+xL7WnUzIvKjFIhtvH3lxcvVHiEpYLdHN/U1V7gZjAdM4M+xFU8/kbVWhnlqmsxgPLAb5R+fb+6
3ab09XMbIBrxEszM2BoiQ4LfOEoH/HT2tjO950cV0wyWr+lpnfMdxJMH7adhx8ukrcZ4xOC7E4eoBSMVC+Mbx3oixng3rKujOR+W
CmJh5qgUTPVEyHsgKzQTmm7B0nVHjI5TBGZMdMaHBIv9zSJyGfN8TXJlro3FmZOF9NQfECvCcuCiT+gjy7ABrg+GqCN4KDDuR51s
Mf4Yv2tFapddsHSXYIf1kvEufZ9lGoi17SlL2bXSEpAykmezwkO+3DJHcFJi79hs9tkOrZ1gvl0cdL53YSwuuWknIjcc2R5oxO9Z
IU6NOVxHuVTS8rFqY6FfHa88AoCtlKngUhb9EBbfCbW2JPKssfDoHPwAt8XrLc5saf1Ug9vnDAYQju/V4837P+L1999i+se+jkAI
ucxZMtcSYXWWgdW69blZYsfWmz/bOekLKYJ7oW/QvEi/0X/CuUI9H7f4tE/oa7gARAsjkjtrN/0EIMXIfEwUEIVlOcKW2UdTsPap
XIyIHYd6ADuCRRtJtvuqdJJWCNahxQqVBPqJle1mHC0HDz8voXMN/g+bVX0jpkhxogKyBfMYd1+Xp+h1vmjNklyK3mOPwCJKJT6e
zroh855xLT67ads8ubHj9Imo7XMkKwJvDYZ5gFvXO5UJMCDZRXl1CCZmWQBXwinHxGGoBISnVAnObY+ZyIymIDL2Ql+6z69Duomp
x+xKwgvVTZB4jiXRWXo8rbZIRPGRBzLVsccLarHhk805bmfx0r73tWe+wCItRd0KN5OGrp7mnWGDqSzsLQyaDEjHrN2CIZoBSeyB
IOP8G6mr/o93J0ru4aP69HpsKYpb6rwX0BH22qvJZd1UEXWdiRrNdGMpOTVzTtARxL2tQkfS6/F9V8uIvoKkl/CVcO8T5hfR33qk
UNyCxLas9DwT4rvybMcvaczZG2YUJOQaKjUf9JpWylDVx3QZromfuuxJXfYyd9vXyu0pVxtLj0MJ7FB3yFME8HWkbL/7/HMhX2Yh
13bjt1LiNch487iKrE5m+5MWfarWvr//4woWcmrGef57OJIDodmFAX5FTL6kqzYdjCEVSIyskMKuWPnOY7PXjK0TmCN1JfQRW9zT
knAMslRTt4roSPwA39tkllZrzJQNgvfWwIUHqgm6MhVK1Q/pamIwtJaCA4F+fLQD9R2BIvwiZD47LB0f278pRW52V+JOzYCcX79b
dBVmX5HIqoM7aDY366hTNwWNsXpS2FLpMIXgLSHdSp2FXdGIGA/fV0ZEdiZU7ClgwUf8vljgD9kfcTfo4YcqrDJsrsDYltOzuZjV
DCQr+30tazBrn5YVUDVfJDPuEnb72Rs9oNMuzDuEFGv1A5nGDCY+1IRpX6iHcA57+aS+CnSxOwab0ZAen6b7+wwls9FM2yUcp2ep
WvHjDK4CE9OU6llI3ok6KWcDu1xzq0/AVShxlDVzzKzymFejGGmQr0XPsK24bErQUC0nERLNWVTa0iG0dHOqlTtfqUds2zUCB2uc
tdJGaFkzo4MNLwy1YmmXl965oZwId1hHwWK+BmaRuSfT+Blm900rnP+nFOoBPMRc537/593cU0iMHQlPcpFWkqpqbI8YM2Rjipbl
BvRO4Eywaaq1hzE/2oCXzJShVhILmaRHMKQ1Ro9hybRy82UQoK43i7XiyyFCHEgYw5RJOcsCILt/e/dxOhpYlw6A+EBJJS7AAncv
lxlrFf5DBUbP/DCf7h/XqVDqBfxq3CQfYVmPfGYrr3VkBI93799P6L/iAEDzmHTjMWil/y0DJtjCrBdCP8nYTrBNA1Ih/6FEa0xS
+jBQvmDDbb0XVUfZJVhT14C87QBXQ6grn3E/pZ3rc8iateRa4uCWQ6yirA5IFSiQnGUzldeiK6keCv5ejv22qtJYWqC7et3es5xN
4hnWixTLsiuj9/NVw6Fm7hQfuR0KfwjR0kh2FdHek/mgh1wnHNnO1VCVcOjjbETB/OHdb5NgiWj+nCr8Mt533hyEKH4KITmGa3E8
LnwC+Rmega/4zJMHIMLnKtuC+/o0+Sf8UQf9L/zmAeikHLZzhwt9phhXSRW9fi5NrU9L6wB+t+7sWTErBjPAxZwuysRPsB5mYoZK
mE6eZsHv2guJZYhs0k2QzbBbU/3nuOWxoQnDrmaE8q+l9QSTC7g3S9n9zDFELK0Kuqe+S43Y+41dmZeMTD6voi67kjXYcbqawPJi
mnSI9mDVEuZAsmNN5t76+Ioa9nY3KVf2IsEGquSgX/d5qKF8vEi4rrYLm25p+Lzat6Huf5o7P82dbO7sd59f7yDsd7Pt8VMa/+HS
uH/dayECyd5/eR9jn6WYW8Aumqhzx4CGKOsnpCQosBlS446tTF3oeOa5JWNVf9q2ulrGqGIgGnMhp5vpwpzN2QhtbIP68aydK3g9
SvXoOxAE7FMxEwcqH1hjCjIbacSMZ1CsFXCaIGCUloblzU7mdiCxpInarSCURe7wChjmsBQdD9KUOwp0MyqCkBuC8dwJyHkJPx2v
YI+b/usDy29SHKAr4Ycz0mqV5hgPdrUymfkVJY0gpW5jrRz2bSFTYoF+mv0WcsRBDFrT3Ey0iMXSuaWIAjmUvjq3dHXFJZKTEvon
zOvQwzYve016KpyXRIW46mnZnBbLyYzug9iD69TTysS7ow/7QcJDE75Umv7p/c3tXSqYShPTkfnF+VKr50+eV6yjNvxGWdWx34Lw
MMUXbKQ0cQDt84rvUJE2MHYKCHvG91MYgmqoxCF+qqJ/iipiRCaqoxc5swraxPaUf4cKLi3MH+lLl/OqmY93ZK5BtGFb3dzuhkOh
WeEF2wA2AiTEq/ACZ5IaMNJDLUzlY+UPwcQRhgjfywj8G8j8ccxY7r+d4r/dQT+9hna8pWoeRQB6qsF7qst8eWrWDhDaTHutIw7V
CraOCIut8iA1yKZqyL+ZHOx/3iD/pBtkv/ua2+PHEeT9brK4vp1K2+9+uoT/ODuMa5D8i7Qa7GU32M/K+23nJnLfQWPK7ejTRkTn
AORtcI23V3YRlgQz0DAIcNUll+/+4e4qjfq/bS9XA9wYfSZpvbviq/q3YN/8UjvlWTpwZBX6BFYgYAB5sAWZPlulFT50zkhvuVft
BY5N2+wlkAl0xR8Z4ag0HPFxSiXaBTdxSz6PbPAtN/isTenqxKkxGsKhGaAjVo82NnNCKHQa6w/1oMJCxJ2Bomx8lOgKeln9B2zg
IPEpDGu9o0o0UKnumGqZ4SIlRtULQD8Exl3gMGlZuhSHCHdXeKYZvR3rikwN5BMabkUZvuZlHlvFvcaECnSNnaoRcL+HFPc1BFlL
y3KmsukLxVfdIBuNIttKar8bdamFfMIDZZIEXoTw8rUugjNEcL+7sGbf7yat/vz3v6QEH1jUAWklpwAe7m6iubeqL1y8cKUMLwxd
C9OjRMeF11w9vn33efUuFqPisLMhLrX+br1r6jl2gWZITA4Fn8vY8I1krMyqQZB9rLW7OX/ad/S1MwxoZtwxs/j5cLPH/QCwG+tN
HPG/s3pnAedQt+7YGuxHyNBDq40VghEuVQniiLA58gm8GotjK6na1Iw4PuoOkZNOJPBLhgU6VAwC3JJpM0NFqWMbcrs7tOfqmo3k
piWczOaM6qpFZPRAKDHpI6/5aFHDEdBJnSihOnoJWOYw36sVPhEHGOkaFp4YcXxkRPUnhFiul5ddm0SA89F0fq7lgKAfmG4tM4l+
UpttLLKGCxKqXFYlydaOBR4T0QFxrS0DNhZuEnhahXh07jQbKtW/DoKPCpQUnp2G6Z0L/A1MCllyFE1mJBtmoWK6cpqVb6HpHJoC
zbNsk05sClaTR5Y/w1srBdZJoR/UWU9vwiGR2zoL2xK/3z2+rMhHTEifc77OvKLIrzVa6rC6f0jI8X0BPYHGyyn19mh/QAMaZ5Np
Jn3i5g6rBPPI17az+O23Xz4+Xv2WnIC+cyGy3tbAwdHPbzDHVN/s7YEGiRf9zC1nc9Ev7HcXnwTFgaZMKWYvho3m8ZOESMi22UDv
ics1wtrFFho5ngxLbDw2QCgXDpWRKtpcps4i5USj2rlKCHwtUjNJ0PYYtgiDWu6z4vx1XxG8rV3B5QgvMlN7DaXhE/B4bAYeoQ0x
rI6EY1a++noMeVGJjGZxYM1Ptll16MNsU6vQWCc5wCaKjhKhrEZbF4OdsmPB0vOWZZvI6STxiGRGZMg6xPYx4Rg+jXHYkcN+XrHD
0lQhIl4NXapj7HJPc98lw2IeLDH1jVwyhLlSPLrPJuXbYqFbedmBeMmight2jGOfZ/4btpLC21GWjYlH1vPkIT6PHTAWNL1N1abZ
pEljMBlXi6I0e2LTw1m6yNUiBvSXcQqBXdoi4czPNWrcuSLWsZhrBnCWsBU6AOeElP5wVxsy8iQIiWgnGL4eWtSQoSdiisjYgtVn
gOGA9mXug6GIH7psAYQI29qMBEW7BzaELRAJc6l3IOs6+3iti+HhzoDoDI/IFrTG5fSiI5o/1EEbTG/E+k04lO5KqrhCbfuF4BJX
d8InQMlu9UhxXTrNI1lVqsVhYx8RsqH8lnwBmt5yhz0GI5p1gFzEXMXy9v7qJkUani1/Y5HjvFDHlnLSzjk31sHMrGRlQ5Ayueq7
aT74FVcBQpYebq71PKduQO86UDiWiBr8MPGKDwahXfRSxdDbA44FIQe8gzOtY/PypCo8segWmalCwiipntwGtSt97A8wNFYqckhO
Ib+kArHXwtDrs0R597EEdlN9dJk5GgC1TGxeE3HNMpeud+dgYQijPA2EtpctfW0EHEdXqU5MtTVw8m3wRIBP672J0dYvNL0n2020
NzDUiEa/gdxGNtSP/ySJ2+8mlcGKa3IxwTuKFd4doiPBcekNltsoqAPqFbe6q7sXUcDzTqRaobZFQjegnAULiys8IkzIRY19SLjA
FuVFBafu7VJIoCx48WK44Ym+o+C3egU1KpZIhlIpgQyBP2RhRNDjxURritBQGW1YHrl6ZtvFq2Ilx0T+MSytDhHLa7ZcJWACxVVo
RioxViocuT2QWIXD4aVuAYiEQnhIDf/9JfqnDn1VHUpCwV8f7hIp2UawsXfByDBiQ8wUncAVG9+eTK2LvP+xchU+5/WrTMZMJLbJ
MnZ0cLGPOFNhnUKf9+TscdpxiqGiCGAfsaPkMfK8jZrAwW9kK0jjUtXrNbHW1DpX4cMK+do1BFll/PNZ93LR6d2FRIX5lGeLecPf
lgqLQf6dSNAwcz1BNcJPioVPMdn+S8MLC0TaMV11U67kP/Ckv4WwRvDmnkI7PTTNx2Gaz5O3r6ZqPFHaBPRZK3Q6VIH6DaVtv7uk
6tvvXuTk/yN24tcd44hXXz6Ny8UQraq4oqsy+eFhQvr6NNw0X/mKrsIPRpcPha/X+CFVioPa7C63YsDBzw2Mo9LJ2KsAWGW+okBY
q1sSDxaVKnjVbjFyANr0SqQBkhlTz/sAAQgtc2unHJ2iZEqTwayr2cEUnbbFfXehXVfciG4JVbL3epCwzRXspA8y7mowuG9cClb6
Djs8ZTvu35/x1RqFVtekk5dLwqoLa0S1BdZh7xI9Pd6e0YRZZpHrWkRY0ZQvMNBzgFT7jZkeCl8RXqIcwjGfB9NugabAbcMykgPu
24GA++3uvO07bSEZ1PJTAueEhdTXRKmAS5YgGU9eSGYhhYMLB71h+Qp/+YXc717lIOx3kw6k5FWLnRCDPfBvtN7IV5T7ORj1f5YK
60Dv4PtZfC0nkA4FEpfMLBs455UrpCPMWdes7qYqFOy+EnB7879f+gisVh5ra9mwHa/CzQB1B4BmuYTFkfeNyI7NTgnAMFYwvLwq
HoCETA/e6o7q6adU8QShKkldVGA7k8v28a9Yx/x5Kg+eajw3CkBz4uvxCq867yVxHH1B+HNekpjJHs95ye3unKlU99lc14ubmSYZ
DgTNIKVEjMokdXIu8V20athxnYTotc/eBGsh/G4B5/W6Ew4GE3AmS2ph6cJQMvLIQX0kFS0S/OXZC3mmYO13ZwrV/twppMrUM09H
rhr4nz5tzasChxT6pOTCzOlJe3MNG91CK2dQjXB6zl5dS08KVYO7U0GJuFPCTyfl9MW1Yo1nDfWpqXsd+srmGlJo/fHOC0w0ywY6
FZftj7u7TxEjtjRbtZvF4zporUGnUCGkKKyo4Gw240/m9+c+9xdnW6g6iZOZJhFIUdYCeZuf6EugZtKxpwqZ+l4i3Gnpcop3xnDj
BYLRmGLaD6W/AXrE6FpAcWQxb3fTHInUEmhyFMJEd4E5dsifNAcrTuea05C/nyFjFqPOWx1irBo4ZwN3Ty/tgSTurQ1ja+n6ghUH
q0XF5G6E9B89MKhmO+D2jPEiLTr6K531790335BvKHSby5PbXt5d5mD3tuY6vXMk93MWb8l+98drnLPvaFv3uwO3wt9ha6upkFkq
p24gN6T6RJjzWdY03IapKYBNvB19cSMf/Z/Vd+idQoxqqtMc+Uy+/tW1k+TgFgbCiAVxJ9ikiilZKNBi/8rjXJg99BQTDYJ0fiSC
pls66sOOs9ovsrbPxkq0QDitWmF/wlrtya/QqjIvvDMfb/589zvmmYGFhvK/QZb9xKFAl5GcPrCLvJv7takjglm8ICLZ3GjuCCub
nXXV0yzTx0hXJlMV1aApQ1yPzyWqVALqx7Tt5gCfHkPyxP58N3+A7ddLZoGSMxjo5ReglWpBx8BAh8olV7dIlda/Jz6QH2a82MIf
aryQuh9qvDgjP9B497unT/Xra53IuLNqCJmZMLdYMqdKWMIfeyHpSUeMjRegNXm8X/G60NNTWBxhLTl1vFTbgxy9FphaJZpHvz59
5OGvfDFc7hux3ODhr/EjgYnlFpE68pGTOPimb8Qalh4N050xkRPN6Vcfwq+7t7GN9f5A18CpbZapG/bd728fP9x/PkQaEjvOlBSx
vzISXWw2bXb8vBBu0dkvgwPh2Lta667X9Es43cI5wqYuHiszUHXwKU64y40MsatlAEcw1i593VkL4OP/ZcFg7p21tW2mLsA/bO4x
25q7E58vQEQMv5lfwWsqcS/nRmT2G28sXvGPWN/iaHuzg5CE4GHIgzLjs8g1kXfKv4kgciewbIAZh7uEV0h702+MPoEkEk0h2XFD
C5VksaioME1pPR7/WaeIwCef/2Ez/qdpC9y5H+7/UTPe787XjfvdP/VuuflwFX3wHi0BY+4qE/3R0pipZV17mFZLhajwU1hnIBHz
X1V+ARfEwJaXShsL86zWg9UUT52FvdbO1lpVY+QJk2gslwPniJbnloj8unt3VUd23lI/OZD0GdiFVzcfLvuRfc9Fev5nJEvx2f8Q
4ITF4PIoL2xmyPFDJXM/1ZvUzvP8Yq6Koh/hJTranrFYBH6fNJBgQ4C7cwq9jhchnVSyhemeN+9LzuDcMqq13MIutWEpXRzHBao2
HpFVMCya0Jx4/wSbSY0sQg9/0bUXLcqKRtJt9apoUxMKBZIhLQan3Jnqa787pBf+RtvK9uk30R5pBB/EtNZWC1xTQc5oqksPEen6
cJZ3Q0vFgITK8pZq9kvVarTYfMq+sBQHGi9KjDLHtKxfhYfWCGtjHy2phZkirpzWh9wVWVuAZYn9/+fq8eHm9o9VnKuDijqAe9I/
ja95g6kfYH4M2N+lovhsv2eSDGMzMCgRQmcQ84BVEN7mgjvXwhEHSKnZbQbRy3hZLva3DxFSnjGhNRwxaP6xjEQM2UARIVg32Cnn
BSefdYZu9dFLHA0nKPvaAKhiz8UWDegYdviaOfJegfnQM60PpqHxDc8iQjwUJFmcPLtUuDX2qU8YD8IpFvlVKlp/2hocYTut/jdc
5y5X2hWQRd9bsXi05LJUjlVClq/exOGNDEhEl4AKjnywfq4J9gQeaMbZeZJ4y8MwM6BiSwrQrZLnfn64AFh+BcMeGiyx72yPrzYE
xdaPgQkglzCMS/dDjf0hIeS/wrYPSXyMp0PoWyWKp8c5Ln1zwZGX7LC65uWgY38QfiWCAHZlyjCWp7aarQl33Z5dbXksLHz2WrSz
73ETLx2mxfHYW7Re3vy44rvfrS7ib6u3aAtUqPnhOwGjwNcrT8fXgMaba3YNywq4MeXrYPb6DAnntVkhCLHnF3fsYjHYnLx4vL+a
osbmGvcAlqA2OduvIjJiT0hgSajLCDg9plNgNpHeYL7nxwFGbJ6FtnM0ol1LHH74a76gWfCcTTOWOIkDVjRbwJVSuKGXMXazeJZS
V6DEwgM15/4OvGTrEx3yUzHdpogVbCIl2G9Hn3OuPB4eZpzyP+/Km+oyLdcsHV9gIqkl/v4wKHtNHHpsTmwkMTK8IBV6LHAMBUMe
usRnKf/y8cOXlHTOJzLNB1KYMPglQ2B9Udj0MHXsxZcQxuihe1MUpo4d1W2+aAAZIO6EaV3S8SN/3r8rrFjtAw46vAWT/GlfwCmG
q6hb3nxQ4fCP3NAUtfbDJL2wdBBt6Hkgcb57P6tkiB6u4uB/sKHf7i49Zj5xMLN71KkOpzOwnq0a8sshe9o4BjRTya5KMaLeLsaN
YEIPQTpeuQomu8pxXL/M10IrqOP/WI6sFU7AsFaSNDy2x0A+Za3UtYc/2oGhmM39nWCLiSmKkeqIGTJfIL52NXG5U9YR57YbNCwE
YxlbLW0E+sigj3x+80DDvH53+8OdiFHDRagUr0Mj2hzGHLFdRIx4pfKQsSy3i4qwZrMvTSQMLCRbZPhutTa3LB/qUtg5XxULxt1o
RX2fG5aGTW+NEmUqKMLV4mSFX+wQfGzul1PsfO8b3+An68oMaMSE7YNj18H6Mea1sW8dZwARAnNw16iZZxY/Z22ylRFSwfb1riuq
+Ke2c0AC0jBYsNRVeNfxs/k3ojTg3nu94zNe2z+IwsE9+IOd+f1uZSJ9043e735E22G/WxuDW4O+oKoUDUkqAm+fqirJy8RUcMej
fFFdyVVQimQWGfVTRYtlY/Mup9p+3cVqyxpBruTgCwsQswdBnpAZvLenrJh8cNYyEU4Mbrp0vlVP5XfXj+jr/veMV0e+sZJTBkps
TRvqGRpNwlW1cINapDbK6zwMe80JWp0qC8waP3oaxlh5GyDOXf/D8TFurNRJE2Al4/sMnFJgWtIocTQqk9mUz3GygDg4c+DgSOKD
lqZS3ZGg8SZ3BHuNeMHLdCwGZzjXzcYRFVj3k8a3fliD/mkc570nVtnmv29vYpom+M4n8JtvWqPpCOcKTMsqbEhTqMMxyP3uf/Tf
19cZsiiFJGNrzanfZyUyZKokb/xyyvffpnanZ3+/y4sS96hr+9kkNThj2H2Ylv1LtlSrjEQtliE051yCgUrOzqvu9X736uLGeM/t
27sSWG04mGz2UgyDidiTMPdQDQ/T7XDz4e7hJkNGnPcmjqdlS894EzVDHteZ78Kx/DCOR18r8iI0hqfNV4weULDeUk6LKTxSRvZJ
1clk5y/r+p+Z0qVwbloiUW4W8bZTYchKKgprgB16KnE8cW5ttQNO9IFubz6ctVSnzThei7BtCoxm7NA+bXyTaDFVwGUX1eY7MsA1
Dr03SuZMvVmOmZN93BsSkCuy4dvKRa9i0jjGONIiUZpX2iyaXT1nqtjGAcoRtARI3xmTKb02H//z1iPyUUtl2MekE5ysuuiKHJlc
yR1+p8IIZff3XfwPdw/D5NQ1ljx07WnmvNWfyN8I/1vwjxnqUaqrSCLwMckmc7HVi2ze+RfLfvcyF9R+t77G/0aiRHCsCHszEf3S
xsSt1TwrvU1A+RJ0w3dX9Xd6vkemOf1iCiWJ2R5IfUXEeodhzRgQHMDMgrJN21iimxEASJPquqxV9iDu29D4frbRxA45a5ZVN+LT
A2NC1LieDX2DiHKVNcbhbkXCZjky5o89NNTXjnmrzWkSOhhAHcPcCeWKRK9zEgrL2RKLMievkmNIure7urgeEdMrtow6awWPdU5h
rD+SQLQKO4KRCOcF1bNM+AXVyJkeZYSy6WD+ENIP5ZaFdF1ooK8Z1GlM8QNtF8fvK1qFtgfhw5xKmEiRn2GuICFJbaN2G2NOrFny
FUejZq6v2uCmtnRoelnimLHYcWukhcSQLbxYTCI6Yiv0uVNICnAeHMPziiXgSwa90duDGyN3ULqmbLlsIJSLIVhmoWrT7vzVrzLi
aNzXwtcVuNTq8fa2QQGk0r8fbkGOzQvT+bvNa6xbh/+trevButewleNvJLv0/uZvuN/73WHV87eYHC6BX/HuGvcqhC9weUyGabSe
DXgD4jq7PGLxI7k7Z4I2mO7GeZ/g2gvKFKdeGNKy8RNI+NPYE0/8RDRcmfrzioDE3s7IyQEutlkKTfpI/0qUxQgzrJwaqmxhy1ew
ZaFqFK+8+NmjfvrjDbOMFEVBlyQTMTuPDS1eh9y2YWSrj2+MLN1Xv973ey5WSLSbUxtqK3CJap+ASP3Ef7wqoNgQljGyqCwOQEyV
mhBRRp8srkhcH5mq9xIijLusX+0Xfvt+N+3mix9AcjvmIz7Blhl2gDnY7BlrevLVQ2JeeiIBeJB8is2fd/heZhf7Bt9Lx5T9vQfo
mqVeYm+1dkqvy3tDj5o+5w9hLC+VRyV96fEGyrJ+b8VMPb1t82P1KMeXnvWqHpoRToXAbDtA9d7zUJCnGh5Rv3T1Y4yJmJLB0aPT
uHpWY/wRrFFICXXMpr+kV15sNpEM1C2tH81vz+Y49dgl5gtRWM/XSjbXpRbxk6UuQl2KUEAJdc+/wYiA0fDoS3rSmE1szXZj5UYI
qyMQ16Cbx0dxNvjeV+we+2iNpBmUsTu7CgLNjgrGl6LiJ5ToQfh/75Yes6pj9V5w1/ZF2z0XDQ5zJpx2YohELOxbrdaRHBpfjO1A
PuXKwWEbuSLJSfo35McoZSZA2kKIWKhbYjjzAgZJ1oWKBD9S/xEjeICN7OuOdTCuryE8QcALiWzALd7Ry8pny/6Q6iWjwIplC/rr
H3Tg97sN/f+DHvv97iUvoR9hF1mCcBjpMHbHQulU3mYylx4BNNwELfxQba+iGVk4BVN/UYX5LQyQEqTDjEXKLISd0wf2GsoCDkHp
Kh4zHFFrsibOZ/ZTPVRaCW3x3BRWgZb+iBw8AoPPlOC+t7YD28V7jMShrR67H+1z+MHOuRXXJSEKYHzV6pHB4PNYRqF8bXE8EGhw
0OQyE9LAr0tm2Nv7/dWHYUn1tceMTKOZtZtLOuwmubkjOwsR/bp+R0Zi4Xl1LAjrJjULG7vSvphWmiaYrSvF+IlrdUIJ1BICVkAk
DiBTUoJ8j5Ry/rpFa/NtaoTuF86x6SRrF+mev3Abk69X6dcvzLqBzEJYc/rPGf8Nlo6MYvsRoIJZP6VihTvMAjPQSxGS2ucUpx3g
sUWIFWIVo331bRw9RbaAzLc60zM5IpyzSl5IvSWoaSdUhOsk9HRSB3KiV4bytqUGx5i+fUGwIwnvIrx2xBKolEbsf+X3CLQTGfsm
dQA5aljuq1YpxcyI0pV6ZGWDYSi4mjTRP7BLprfsoPdajZ03R+VmYK4bCtTMSktBn+Nz9b8wtW9p7DbWVZuEu7ApUMmKfnv/2tpJ
xWHbwi2qjDtHO/Xh4TXQ7MUP4H53SG/9VPhHFP7dn3cPf6VwzBQaSWvUWnzl3Kg+PkxN1PcPUw91rN32GLnKcANq8y2Hotmex7qU
JPpKyHPVhn7esFmL9dcZr1gh103Nmv5odUrxyKBfYH6ZGrk2jUlmgVHaEWvaX4aScihEF5H0o/Ss+RGmx5NChQ4gl2tyIGTvB+Do
LjVS3oAe2JpHHqfYyCqdpoE7NLqwpClCLyWkgmO6cpZU9oZolfLbbJdJm/TntM9Cjz4E1dfmNvU3G0zwiRei7VG8ozCzwqylQ1+R
YQv3Lder87QID8g9w8poI3VYiQV8gcW0xIA6ug+vuNg4WOceqj/vHs7cr5aKn7guhxjszLe7vVFxNVXxfXAGJ7bIRdcaPSqsVaH6
9PSMQzgCJmjCZeDnliJpVg0uXrql1CLAlVff6yGFPj5Pbva7l1LrsYVg6pSKXWGwoNt1cqQb6lhXWOo9y857teJ9cIEod7CqoWUG
bLrntVzN8Q8sve+JlhMfzJcPv949XN3/9h2M5f63Aw15nlpVaI1PscDszJHUHGya96tPer87b+UrmCh8GB9D08JHUNGpZRY/zxYc
dIXtSsMO1X+dXBp2aNJ9qhWT0EoWzEdzohjcMq0Yk/odvzzDS0tjeRyhkGE5K7vkfyviBMc+oZ7859dIen91m1OJF/oKW0cepvcL
79i4JbSEl2/D5utbaQLr+RzMfGgpXEJ2JrHvSZF8p65j7THTHLlaMN6OLQuwenZkPvvdhRcMfsX/ubl9fP/X1bvPvUuWXoXJyZzf
PRACHx532eL8xnNfxyq8x7NeUoIg5prsqUoQVZboQUP70kJG6czvGu/rVr/NamB2z3tduMeG25xeQ2mIP9g0DMdSQXfAgrHGhlTa
gJU5f2GwwmcuTGkrHyszDnp1hoegVpcPpRtseUjQsjB6Us7x3I0f0e0EhlZwM+VYGD0+it/+P6lI8Zy13e9eSHpjruDjXdJGfTXu
oiVZdyqGxWwdBZYb+4zoue7OTIE6yLFW5tDdAJ1uugj/eJXRsJXFysy2F8e4rhr2104SrT7lsGI/y+Yw+9Amo3quBF6sO2EODYnd
wXRuEZ2koT7df373+O7+Y04TDBXDMMFDhR+Tpw7yiaVgTL187JJfut2tPvDviDBMWOGWtJ5h9mYe58lrZaQqSJeR+OSQSLcQzWCd
NE4IKZ8kDZudKP6sR0eszfoExYhlOHFFpgDt+mGfIxemBUfM9lJ1qQba8kYWKOBCd/f47rLbBFm47Ac+zfwsX/uBMZbLAJ5dRIQx
CiMQy/jk2LhwBi47cRyxnwfgzAOw363vl3DN3jGrU1ZK28vq7WN3z7Zm3+++hbL9lXgUbya6kOjjGt8n5zaQJZ4Eh0gkHB9zJP0y
b/+MyznZ5t37I+hQy5uGzQ90nOrwFrBABFiJrUV6nRUJbFJzkdeXmT3daxFIbEgE6JxXtnL+uuL6Xmz+nPzVRP9x6C1PfqDjMBlX
kZExmK6yBM6IwN5RGXuoDNPz6lR4SWEqpQP/x4R/Y3Th+cEZHErooGbgdFWUXz/47SrVi9d2sTmMFzki4PHXwrXerwyx4AxTWSIh
ixrvBTzF0iYbXTshp3QqtGolgzsQQKHPij+roD7rJl+sdFeq4/pWNUenu0cyHM1mqMllKIprsgDRk76SNoZNVIncs/pmItV4CjxG
xiAJ1hlbH6VZdYqd2XOZW4qjV9czhMMXcqrWxutNbJj97qLnIkUquraGrgJt1Tix0VVRDd/y9wMRPbWErSAR9kh/xpOtDtMqwqtQ
osYvkkf7+ctrfRpffK1Pv86C9xc7Jb7CjuBaXYbytelRIk57RTn5dffbzZ/3D+8emQO/j4erpl1XkH1bgH45B36f7YIzXoLbqaAS
lreIEXVQenUMXXBbW58A7XOo4nlS0+us5SZOz/lofxGjuuzXWatM4vj7M9/wW6IaP+cN9+eOYRBZmhimZ9o+ikHZn9rAkjVZC7d6
XA3BaCcOXN9X2BWABlNgfbBTYU5te8vsOPvbYuNiX5OLU8wDWcgYJmgwNjdVs8eoTMb58O7MJXtIjugZb/jz/uGsN+x3LyLD+90L
aKz/XO1v0oJ03YjB40hnz3YgX1w/TA1kMBpu75NpcsZr0kuS/jzjNZxQIpx49kugHs5ZlB7hx0BFNrqlgYRlfJRi+clzfe5nW7KJ
fGYuw9zQL2hJhiWQdqwQfM0XJK6K1CwAa1KFDMV1f+ZinisatxSNM98Aqfj2G7rfvcDB2O/2ryKNv+7uvzzmQMSQtyCTYi5SjrRC
XVv7+CzH2t99fLy6//I4Vkg7tww0gk+/ZZUZgRIrzCSxPb6/NODO4kLJ9cNiUV0U/t3HVxvC7e6SH09XsWSAQRHWNvd06UMQMIbQ
VLEXQ+op1ouLejHtv05nkAJRlfCfs/6E+d6nAEvracFviY5NV5014zGMqFn/0zCxGosnK9eH/t4uOgJXHcZOY+k9lKgM9CIKjx7j
k107kccZq715QyOhYIuhqnByNmRKhssJQF8o5dhKWSiL6h7KiP3Qir31cqxHvw8kwaPCzuvCZGk2YTy3+/A/JWT91ziE+1fegwNP
jo74VbVWqqL7kOvbMh6FtGTfbuWxBxLXLpsPBDjpGv9iqaPp6GpKGR1b4O7bRyLUMs6y0IwACGPcyZ/IGGb0SHIA1hcGsn4a+ppD
F61E1E1tcvhbOL84vBETy3aRWjJYlcoOqcZPB9eDfzBm0fc1DqFu+csMfdAtvVamZ5Em5RBBQSVB7W1dNZzdj19yhdUF7L6Cep8+
c6GP8F78crF3X3Lc9+lYvvS7u26TVbHfRiVgToB+PGlIrEQju7XD0WKCVB8Z0anmRQwFOBJltUaFISwYiB/DIHw6WEM2eXyUqQ4u
Knu/7n69eXy8e/grHaE5trXq1Njq4+gwwkvo7vz3xfNXAFRfEAZ1jXJ6BAR1I9fcwnJ5MVdjlQdAfrZHutkZkZzzx8fVd76+9eZI
B0YTTtymmbgtpoATntDNqw/h8W4taPq6SkSBDe2jeHhJR7nTsk2xwdv0t+rBrJ1NRcmxSthvKYYj8xq1AoHhpcT5NAxGTzinGI2x
sekc8oYhsHG/6THHdriegqU/8s6ERo5r5kwh1F/oAWzTkj7eve6u7ndPnaNvOoyizG4eYFyuCEu/Sn1kO/IwSl7cJd1ZYqch4bEq
I8hF9zzsR5HsGpzpzeOaOHX+0MYo4ut+vz9Qihl/Fxagr27l/KLhYal2eH/321SVzFMWhgT8itcncAVwcIgxqOYWHQUnVPB5QbSx
Az6OhMyHReIwLZFeodochG/RpYyUymOIH6+e9r1YWpI0tlBY9VY/JI+Eu7Flmy2qaTt+v3n3sRivFSkZ8otrgiB4hPeYeayMr5kC
M6b8oAYyH7Ei42wjQCM9cMc5u8pN0OVVtat2Gy+kHRil2cERuc+YQ09Zu8erOKd+RgSBDHA0evf4vCklFm3G6ASmhl8RGfPi5q+r
d4+v8e1bbuXfZRsZ9//495nM7ynm/XeYzH63Ol0/tr74z9W7gXTbXcOoYnRl8QuvTz1fHboLA5iJVj7A+uGFOJfYmWuiwcLAKdhG
ff0rGwfYjloq1ZppxQvIO636TjRzIJo8U8y020Jdsy9ItlhX0pFXn2/2w6wVwa3ICFjsv9NnHUM9isyqGWc4HAKDcQmivPmV1JX7
nNXom9xWn9oYR0pJvfpU9rvvYTljg1a8yIsZQTIVVRFrR5D6oE0Fv6HI5OhlfKSa/UDxn0tCYKpLKVKpooj93Z1NhDPAmkOV8caC
63NikEYceulLW5F+XoN5qc4p/cnPme8wqUQrYqAZNBWPXpbRysNSLDhFGXUrd5qe8/UfbrX/c5WBXerIGdyWS2E0kWG1pIE4QEuB
Hte1EdZGqMUS04W3aCeCv8BSb1tZKropJcDEHll2OleapO7dtbCJefR8SKNWBMumhYp9bMcCO2jtUmVnj+AczUGqyRM8BgtQSlxx
0zrXIPEOlPzCBVngBdSQfcUdLtL8FZI5/0bSQsR8u/n4V/cuc91QNbE9K1GBoBq4QoEsTElfuj57hdFigTNzuddz4wikCDOG0xOW
HJLn56/KnLte8PVHjg0j5c3jmwpQ8nnrc8vBXXBpau+n0ZJEViJVFKojtc4bKzr3IbkpszI0x8wPW3mjwRSikQeBXiIg9H43apRT
cNcICIN1aJRMusNQU4aqO3duT9S1hMcwGmcYSinCJjaFo6+JbdSO8YRpIaj5a35qOQl8TV4roWTCrUoN4RfTRLNlIIxhk3itA1TP
VklHkNWO65X97pX1AP707urh3e9voz9eaYNwKnVDcTnU6zT8Qk0B8HXtRUyAaF5uHUH5kTcNro8lJEX6OUz8XMd6296vuF280FSG
hzlk9yvTx3Oe1xP/5JjOaJffJmIaF/L4RL9mIbe/zauOgdSrL597yy2+XmgjgoECMqvY5/CwGJ8tJPv813z5PBrsX/8GHu6rFOIr
SMfxuFMfUo9EGBHlc/VZl7cMKkP7M4y4DA40dLgiAVkKtI74GIGgvyyCT3iUBePnN6jT/3s3El0E3AOEvoVNHIG25uj08Dgd2PiW
noCEutLS9a2tVUfes462izHiebvDNy78gf97d9kP/PZw4Q9gHy72gfNy0bOgvfzsGR15/+6Pu8Gfl6y9mnJrq88Ii+s1+e29G0Zr
DMZWCjnx4l6aneBoqAVX++gSsCK+XmAb+ohCD+cq3VkjSCUfrzfJW07ytT6+373u/t58/Ly/exhzLvELuKqkCS6RKcxB1OFh7hPk
39ZCh3NelboE098PqQso+1yoiJtEbr5ouJVxEC0u5VyYOReKwrnNoLRq6TqK0sKcNxd2i34+9xXrdbBG9kjzpy4E8Q2tqbyvcuhU
dRUbWxvdimUJiKhlcSomB0x4aWBo1cqCAxCzpDHFC5QjVp5Qm2s/4os5ViNnsg4zVzo5OEeSgR4RM5YH6hI0Iy+mOERJx2AF+5Vk
qJtgDxV54fkSNSUEQk0j0MM8JnC3O4jauVKCvxznBg3gsZ+FuES/yORkTPaJ1mRpa56EVjnsbl/4Cbw+stnZyItRQ6tNZU3qYNGn
J9kc+PR9biLUxbmbeLbC2e9eQm3td2v1+72sc4z+xiTZYLktRBvs493zhTk8ToV+X968yWV+PQ4wA0epI5Y0Je7Im0ZiFXgvdskk
H+kue/vuKn7nkl+55VQu+4GLzwBrdMkP7HcX34X9bhZLy+5Z3I864G5kxubo+7v4kna6ASyONXnBwvpxOG4Yg5mDYx73tcqQNV64
7S77X3e/v/vzLlfBz4VlQbOSuLCRjrkczB13szCFouoAe3l3qv0GDmAfGMUHPexena5tOSKZrpjlRw5TiYtuZPeqDRCET7HVIu5q
lxcGMFj9aGO4riKdxHCNr0QdOhyi0apwhFF8WksZV/RAvSuhvmGOV/SV0WZ3WElXYVlChxOygkXcXLDjs1bX2FfdpXNSIyRG/VMG
XkAG4Mge2H59zZhgQtU2mgd4rLiwhPnJ89K/TMRSWA7XsL7n/rzFWEwh0UeIGXNn9XADjrNa3kKoWBUCHaEiMI4a4btgiDXVF/os
rsf3MtGMoXex1eiyua3feuOmqKKktyOC9hhXqr89eKh/no/n6MiHewjo4VSIUAvLVgkIHqYk4fCsRQniu8Y8iLBB1o5lvfWaAfEE
frTCqjLbrzOt5X2itbzEqzHwS7368eaMVxflQUEjsn0qXXDWfQ3v5TioI9SVfZMeBGopHHXK+zUCGPsYlRE+/5Mr2GnmkmuhXsIu
vKSM0Bn5/f5QdwtruY2vp2OqzBM8oKGRCw5FNFDUuCJyWjKSWNc2S8GEqG/pEOMOMSF6XBW6EMKPmUmmbKGshBRs9ZKFomd/8/Dm
QMMTSwhVD9Hv1zpsYNXossNQXEFgj4N31mhV6+Pz1w42Q80v2/xWBn7ZX3rUOKz7m0t/ZL97al1efA9+vbn9I3fWNgpKj8vIl4Nj
Rtrc4VFBnOZbznrFX1ef3ufU63PfEYH+Pzz3Ff0yRp68HorgQCZeaF6CkSEmJXKP4paOSP6W7VAhmRVusI2s1R0pi6y9yX+dNLNY
UAITL0J1BbEsyzQzvTTiVuVWBDZK9wWeqw5kx5aoznQd0G6lhDeTkBO9Xw5EdqzT1ejrOko8Q82V1uBQ2YPFX8Z28NQX/tyukgO1
IQYHaam7VHLGuKOe0kk5CcOemolQeniUMY8e7/7P48F2R3K/idIqFzZeNOAoWPrxIlOzZ0J5DPXq5rLf4CwOXggv9o3b3aEV/8oP
dLcmL9xE/YtbT7kw3bjrx2Pit/VfSSXNKG6rh0/Oq2Nnc9pWXpuYrGrHZnqUmRYuJzWTj2Bch0QbZtqp8WmGWfp4KKBBNmbdF4Y/
b2zVOlTXgYV6qaDEeKncEeuwWWZe0xNLdlkJx0OELym/+93nFxDg7S9cXpe8+3yVscXmCnRYmaYHA+ijVXh1MKKywDZ+sYXgjqoL
aG51CmbA5PuMlzyMwF4zuwnfuKjpqcBuHt1GG+NEmWksWyRrobg8VN814793LsBcmN9BZcHUh3aAmMZi9aOX4daFVnWFhk9udO3b
Li7H4RAj8UsxrRwbXo7GG4YVFUS0L26DOi+s8HSEoIY1J0qXDbaXk8MK9x8OEZaOXKEnsol+vr35WIpezn4ZGcmSFfcCL4t03Lep
bPvMlxEn9OsGFamGsMWNVHa2gYMmc3usuoUoq0lSjGD5QeEcMzkScv/qY8CCvsB67ncPr7+g+90LScevuzfv3lx9vH+cmiupXESE
Duf9fyioiZ/nOuTe6IHOVUbUPprcJHbzwIqhC37i3RWmccH3Y4Gu3uaW/wt9gkf+f856f+tK4KWYWQEiE3VNFqiEUyVN7iwb0gz+
WkmaqrXgeq7zMddGe1Hq7YMPXb5SWkJvK2EtPr+MNHWBzh3pDaNV11Og8jaDARPv/mizLIeAhWZO8b6RghB0OD2pyU3rselhLoXr
KqECDMg+yHi8tmhjA4dLtrdZ1GJbyvDdVK6hGN/rkcw2d7d057Kafrj+t8TqdjedC81OY9I1YkOYwzlJpCKPBw0lBVtpgesw0ICw
eW6oe++zXvZ6grIwd/8WdhNDcDSo5FgOuD3d/T9tumfrpHFabmFMWuDji7zgqM+9blq9v4eH0cEdDehB+AvoDWcLdn5Hqs4WpyXh
BsRggR56ERh4T0478+f+mOKGovt897mSAfeop77RNkV8/UE3TU/zZQxV/fG2YCI2speFvSgyYWgRRvJQ55/3bunV5AGPh9yjHSp/
r6N1MAN3ykStIvD6RcF2wHL6xsFbBvy9j5aK8PP3P8h4O/UyBOc2MVzlrr5pkPpas5EplfowD3VGP2b8trnGgvSYk1OAbTGk5GKl
KYsA7SkrMt6r6hreItx2vyRCgbC9ZNvE5YOVjD+zAx5YH1VSGR844iYOOXGYB7pWLVZ4tZuP37uw7Hc/ytmLCcG39x/uDge52ABa
jNUpk+O1PXyrwIoN5HNXsQzZ5S7wD3cHgtmsaGXGxBUmv81PbCZznvz+kTzPLcf2PQ5svzu4Ld/ByBj/enN/EP6SIxDsDE3OxhqD
eHyc7lW86oBsRNAfhqNLHdSxlw14WJ4iTrTRmDYYOl6JXzxDtGIMrzuAQ8tpYLBqC3+vsLwf/f6YVsTAMfLM0TgVIQiluvb75498
vzsoCd9w7WDrQP4rVl+pMPE0LVs5lZ9uWE/IZp9bXseD4ukRw94NUMG4oKuLmN7ctSmzj0cEUrTj9jry/mnyVtgYvsY3lJ7BgLA3
i+yBC+rKsF6nVDKnCEEzjYVhZq1VDap1oMuxcKXmof3RWb9hldjj/Zub1LVfY8qYXSDLavo3846OD5s1mkuAznkNh5JpvJ77llvO
qntDguNj3WTDMd14w7jNLP4WhZ10xv2Es+Qz9xIBDPK3/xq+HQj5SQcuWTn+jG8PXh+ZDnG0avlo0jFvbrqPRzR3ycr2zOQln/3x
ZJZlyqNLvH2/m6TnW+7afjcfgZedHG/AEuU903vOJJ921pAf7v8c2uiPfODAw9EwZFusqcQeB3S7bEU4pi+HIndmsK60Ddb4LQf4
3OEVWNy7h1yJlKJx0T8TlajQRBqmigWBlYExXGBR3CFINaxrRMjDCYUyLlVXXz5d9hMZXDz1j13qMwQ9uPAH3t5ddC/2u4sv0q87
2hRX97/9NgHdw/i2MifY5XLYiTM1y6/MQUB+rQjkFpKNkAxhfGnFGnGpb316B6P7y6cX/pomAhpR7QrN8LpSMrFRqyWB1fdxTHY0
tAYcPwE24cCLWFtHXvHpnmQPdkMvSR7nl09X+4Jh9g3WM36rJdIu/j2qiWLyfqPPUWT+//bedblxHFsTfRXFifpZ7cCVAPkuUxGy
TNvaKUsZkpzcPjvOu5+1cAdIS7ZA2pm1p7pmpqchL1wJrOv3zdwdQ0BthKfy2U7NLOfF5FQSxuFEcJvhbR14s4//tznvm26Wa8pZ
E+xOgYnAoh4UbRBMMArKC0GGgOsnKPFQQEvx/m/wKpp5W4Th9qYG68rEJRbblfPzev/jFAiOaaazXN6y4Y/dsqH7+S/+lAy51nq3
m3KIouoOp0og6S5Ht0lCcqM4EnVYbNOmxCHFyLzt36IUg8IKXaxOoBcf9v20I62Q925XNl3KSnqHMuczsjbd1OQ5chNJzzHSGGaD
myYfMxWJpITQEOUoAPxGKE4pKx7m4SgwcX1dRYp1gEm9nFLOpDnOZW02XAy64RQeh9awWlwOU0SzCtEXY6W6zcqFPVxyoRaa8btz
SrIsdaCUNA40ZzMc9jOcLjin1VKGbrPwIf291n7o5rspDK2fiYsfU/5A/G2DD5cL/o1t+qzZXZQuThAYcM0dKSWS+FmG8KZcZs4N
MCP8RHCd3eFIOG7fBtY4LpLVC4xuX1LsjmS834HzfqCQEX31Z8WYP/X5rTfLgevVgk06CVh6jj46eMKEyYRRH1sxAwNE4JyEcF4R
7YE/44hIiqnW+FQlbzWn8KLH8sYMuhNOi7TsjtJkKCc1E1iA3BD4FCi8f65+pGJvslJXwZTUTfBcjXIwGWl06k8PsWcDqoGxcoN2
LuiIkGfUmrjKCFKmwCdmYiXMXU/7yv19sfHEWxel/LxHF8XlNwm6/becrvxq+S2m4vM3MG4Dqy8VtQiMSbLluOm2+Q/dDJff0JU3
tMBqRMxr9DyNi66hNcUbeAlCzmV0SJ8PWG57yqm6EN0CbBjPcFI61lkCGM1GVRCEeeBf2Uxlq0Z2guB9doPwGWJxILj9sFHps39l
KNc7+2d1Xu+M5RR5a/EjDhSzWZEaEsohfnKjpIEYzBht4QQpU12O54YXbII5g951gj0s5N35kuQwNKwAA5MNR6h5GxMGsLZeEVNA
hMA4NGOOxPxMk9cJ58D0Ia4M/NrYhi5fM1OjRmCXkRrbHMjbB5ZSD5k6WKTdwRTCYD1jepI0THbwWZqsrCKaI4hPRsQEicq5gh33
+nOMh4bMQfhhxVhzdkjskH22cxrNwtKFGALXMZZ9sq7fpTrZdAt3MCzdASJpr99Ww/ZsmBETqmyQxFlaa5Wm32RNcbXPNnzopTBM
cYCOuID3BQ2EC0KySSC5uMnMw9uRZlVxmJtra7y0YTD3kTRCc1IC4aK15YgcX2M85YuNKEfObawv7PR7Dchr++5VSN/f1Eq5Yr88
HLe/fLpw9rBoUDtFQG4Zxa5pcGU1urRTqYb5NaBENJg/Go6Y6ap8SWE6DXXOKriM+O39/B0o4BEDy1VwI57sZYSp9yGd8qfbPJSI
GtDCcYUHz+ZKHLflwiFoi/ZEGFw1VyaUYtki6g31TYx+aLafBdS6PN1MrZ9GObEIcH/SjANElYKnF+5YBDg2ZeMlNwVBAhMSiW6v
4n1NnOh/+QEwuKpGI4mlgzBl+CB4gho5kWwBPSjQeE1ieLEi1uMfa0NCAjrPaMqnAuIUva+ONNH5jqzosizXcN+AtuVC55i21pSp
6WDgiwBYnKr13PjgrdsNc6GmSiO1ArPPMmrBJd6kelsDEwE7xgFrSp+l4aXHQSISqEICjJgQ+dF1RAAXuO9aS8+DoKMZgQonIlmn
y4NDn/E5318sGQO1JQBVfXjlEBmccvfgYLkMHzsPQP0E0QGrLtWU4UAQEjA12MUpJcbFBNt4WkPA7sAsUohy7sBq1IUFKT01qKBx
z5ZZllPAmMEWS2HXU1gAdNrD50kcz7YtKt7ZrN4Z1tp8MGDPpVVJIxZwBGXwhfZa3rrWGTFUg3x4prKYt2pUCMnvMDVYxTj3xbWu
Xc1DXqL9Z5zcivVa8mwO3fiGqlhQbmxieNkQoAVGIarWJKkLUAhcRZ03f4JwCj50ePIto7zmfMH19Fgp20k4ls8mJGZmo/MVuJqa
UhuXTYApZFIlCwtmfUQzMsU8IT0UPn+sYFYeljSHMAQVwzF3ps6LUXLk9ZReQ25+Wj/2cyzJxRxN7MQZMov2g5hrh19Lz2fTLb9m
yEP8uHAfQ/clm79d4Y1R1j5K0JhTENw05aJojBlr4dLz/w1rXEBD1aCLNgipNDFUkoDt5jDIoMjRULUkxbUrZqSoSANQFDgMR3on
XAyRxa5RH7yk/vFpgAGIzADUR+tohFqYN7uqvIODA7VS+B0oVdIaEwj7xAuO3Bb5+zKEyojmA6sb+B+pKJKpYfulDdUqgXD3EUT9
4BL6nTuYgJkC147j8izuUFhqiQWNtpBTFDn1cHWKmLwjL46tgGySjYC72YMiWZz0Q+6mhjcvohTSJoeVgzMMxlWgyWK5oxxdI0IF
d9HtA0sLceC5p+gL8hT3V9d76PK1ZrDX8HgKnwZQPFdwWOFVtc8RpemM/mPdM3n96O1TunpMTA6TC4iP0HeTFH3VqsvZFu/mU3h0
3GAXL9jNev92f3h4Q+vWpg1nBxwDQbbqGmu3Ch2hwVJw4ommJ3LfRIMYn6DeMRiIDKBUnqA99sTukL9HK/MzDZqCutJV3N54jk3c
rICTIwH3Hg4WqM8j9UJhrBMhiU2orgn3gFuWxRdk090fHup6SQAzMF7J4oeQVpxPNZaLBaYFXHdKNI2Q1PBhJgocqLU84NZY2wjW
aMYFumEA1Tv0fWsHx+s7127o5j/hNwzinVsHLieHEUFLLCN0R4nIri3puOJTo+svwv+1BT23wpeKwwuJAId64bvkn9Xw/FZQWDZg
nMIZ8lCCInO6lY2xJMcvVereRUggGh7F8W6lja5i483BXlYMaNPVT2ro5liYf0J98gixXyLNtwmsmAgLS0JphBGE64/oukGRQa5C
sDThOw//JEFxjTwoLsxKCBs5peFZRuBJRxPJHI3p0/P5NA1pDM+AY1I0CJxZsK+B9zsUdrGsULwoaA61xrarpTvCsvPplNgRHuf1
XnBbXc2mAN3REDR7nRLaNHHIpIaSxL6XS08RSVmfFu1h6L5kp3bw5Th+1aArg6KFFptHyxFtToquWUg9V3ICf27kBf9Ais3BG4YX
c1IujOJ6H8bIxtl+81wNXoJL28mCB2VnYRwE1N6ALI3EzJlXQmGMPryDNpF8ZyMp3zbLofsdVrr/1e9BW5hIGqLIGetvE6Gu2eSJ
XxO+KmminYw2nEZ/hOtryZ4wp3i7bAcwhdLmUmAQgy5nUVYYvybfK1Gmzel3FsckpfMVwnqebHKfSlJEMRoLxram7t88UC2Ux3tB
kGWrZfzq90suytB9wdaChQ327uPrfv+W+m9agRWg3v1Hx5QeihGfGIKrGLNpQQXlEU47YnmurXa4XAeZf48Zmt9EX77awQWPTCTy
xY/cJek2hlDkYtbh5TEfXicREAkYNi4fTk7QxzeW8BXUOypUkbAD+86StFVXrvGyOm+P/UPu+2zQA+xNlBH1Sd7q3M3rl3R5DcqF
DtnFKg+R4m0K7wZ8UAaiskSph3PZ+E+JT+YWEFRgEfdZw8/yygKCCbiNMwARPsC+4zjH1Dd7wyw33TY9pJclmIQxidn+hOP2Jhg3
dookMAIT5QiaHyqHB5OskjB0sxyF0+oI94W7mD5w7Y6bLDK9FeIhUG4Vc16ffjib8XYhAyzHCiXViIFXzD6TtwuANakRMHSz7Iz1
LMHtZJW5NM+2wUpbz2ZNR6cla3WWH6ysV6dul5UXF7UE/0eD79nSAm2xaPPJR+/BKSIYUPCZEF3HTrUeHl93o1sIFEfvCm/EFHZk
/ou4bMP6lAabWqyYVoook2XPr0savR60dbDOmDc3qtRQHL1roOUiW0eTP26wFQ6J39zI9qNZn1ZmxjPM19gm7rxVzDdMiN+BqYqx
xFAdk7xB4g72mwlfqjCBJF4u1OWl2ODGVy/CpptjKTdddmoYoi6AGsSp41j5slNjlG0hmclxFCbROcemxVqdgKLIsiwVEZ1Y2hXw
wTmrXpuhm+e4Dv/KNcbS3t369ek5w29CKwmDi9akKBEVC2T9fNSYT9Y0RBnLWzo1ct9bBcR3AHq6QUwliM5ohHy0A8SM4sEfjga6
80bjHOwlbDvByg7ahkzVhrLbZ5G5tRB0IhIZW9Mf52dZ6BZZQqxUfvqWqSE8WbJzdv2VgCeWu9xvfa3vIkoMlgoLVzC7urlZKERh
kgeYWprQlnPnenr9poXZ57Bqcx/pTZd9lDdPDeVzGHYKO1NaZrptPKeASce/NPGhK66LL1z0oVv+Ilmvjod7CwFpT56Vw6Xlfkb3
Re5JLJoyPnoEluW+YIGN0o2KZquGQ6f2HrPdC8yNwSxFRRsDo3Sx90BUZpjpQMHngaYmL38Ge5rFjKqJt4vB6miJ1QQSbVqvUa+z
hRGtkL5ugrT64tBGUYWQB4v0fLLMsMXE2kAeInUeFh/B/eeovdCnLxDATNhUudfJm2q+hEAYozXMRcCj26CXKMsGLZocxRqckpVd
iZuOiku0yP4cs/URbSfgHyZsHLAjcGfizWfGL/PsKrBK2oTSs8kAPWCH4eO0X4gYUdNCp3AGY8Wtz2OwyQDXhza526nrkiCOlM1L
xjJL+cGhTX4gyJF2/xuOa+jyo/D7fLZDN7rQfpM1M1TDP92NPsLSabAEKUnaSLB08iabFo1yHIzmVZ3jXVHXtI2ffb9sBzCN2g6i
4xqMVapsRq4kOYmZ7R+MAZ82g9Vs7w4txL8RU4NIeJFBuQXJhrHW41KMWtKXGA4s6I1FofHk1s+4nDbMcd8/+5xpz7gN70ejvWo+
KsbNGy1NvJHhQI2jGFCCSUjFlBfF/J05wcr655RFXCow7xxghS8t6F98KOXWOWxwDt8wejAgnrff0O/QTe37F23YCxZmbvc/ilQi
LRtPEI0gYGWKbMND6j3BizXl2sIPh3ty+TQ/DJ/tEdKB6dyn93x195vu22Y+dN+67Ov9qn8b0eQ2mI3v39r8LktbbArBW786vJ5r
RPzo+5+rMenpZ0RgkHKCPPjjIjZd1TpgHmjNX1duAtIdn34eyuJgjUxeLey6YMRWFWaXB5K4+LacCQiuFKR2sTWHrojrJyLtv41H
mQu50EMEEDz8KuED4fW0tNv4GBYIUFmb3W34+5DHeZuQoasYRGr4WQAry5jFmCJyFJrMW2Op/q7IXLbdpCST5WefNToGXhBTpu98
XtDQTYzHFMsKa8uaEDm7KCZfMB2zQimjPsvUl6pk+DnwDLGYs5Ja5PA8kbDoqCIV9Tn4xpFQdE9VTDbaY2ZgkS3XoldGCOIw4HL7
gRFiUMsMcEzp9JB5mqvzn4J6MyaHxHJ/jh+Ngb2SxOib2aJRgh4gY+xned0wUdkiHwgTvKTnwzGAaZWQs/kI98vbKJcZFlT5lEA5
huJEoDBfu1ciPsA2J2SgcuQB0Q1S2oY008tlysZWekZ1JNMBiYa3y69nnpNOkDUz5JSQyYwLsAyoAtUFMZsd0TUsA+7G/VvsCSmk
BGhFrXYvXjpR9MagYhTIzrJSbsSBik+oHuWvw4nDan4XtuVobZapeKOfeBVrcJFDj2IMt3OD4CGO+7DMPynXyg4SPSdwTCzxsQL9
j7YFpKVI6/lUWdlYto7Ka6hAm4X4+kYf593/OK0eXh/McffQ5XaUYNsg15/xjo0TmLLmgJF9PL6lIOD2lwECxEA/5BHurNG9eiDE
JVFH3EW8qmALfVn2RTEFkhfGS2lIjLJX9WFf0mp8roOIbQs3mMg4h5IHF8NltmiW8CZzUCSnvVEyS97BgxPxgXV2mZRNl+aZ4A6T
Ow5XPlwdgZ1ofD7KX9hoz/FYs0o3Jk1c3b9NV5yz32VgQzf6BGY/unD3wodmPg9/c7Rwd4s2cKOXQEZ5Y0h4cJd4gP/BpyvWGoiL
QtJnFt4jCU8SHCAwa11CxfP6eZ1momAVKs3fyIwnQaZ4dOVtA/8TlXDiXeF2rEfGXpbrA47/suJh+MuJH7plV8eYJ5t+hxngxzc0
d59yti6kIksfpEQvy5t8zrqTkpOSEYb9OXJcLVRKCw7XKlWW9hBzOnXkEYD7SyfpUewaMXGG0M4VAtYmIADlVYlXOmcONIy08Tza
FYnDN1maTFMB96rR8i4tw0ilw7p5DXoZQnLZSAis0B+4NpvuzSJm3jbu5BXDdxNu4pa2oAUqUhA7ImaNczGj/vd3UE/h0BIks2Wg
QDeaqmsz/sCchm762P8xx3VtqamO6QugpTPIfFwvydOUsLIh70yWxZ0NOjMjUoCNH/drUIV6V923TB8mcdY5pEMPSHErQ2Ucv9hF
Ajcv4URRB5bEywREuBJlPEJFdB2uVFz9CCUrUuzvRoAR5QstXRIzXhbearDj5iAFD4dHHRJp2QgmNAiPWUCSYRt4Y8QOpxSaWgS1
T9OzNM4lFkllYXEYJYmkkAEG+Ljy+7bUrsGzen69VXiyXxxVYBsxapBTIukXZWKgPA/MJ9cID/zxSJ+ba2R4BGQoO5uyVoWCb06j
5s9baYFJYdGWW6/X4oB/QvgomFkSUl1kq7o2tKFb+rDcd6e+d+6QBGkILS0P7mK+hwRoKG/zxH/OoVPyS0kNN4Tlg0Oa5IWo5q7z
Sz0dXMg4wwSWmXmgJsDWil+E2R7qZeU1bei58RQ6WPmTwKSXTTPDAvtkpL7g87ZQpnC5enz/Jh9V1pRCla5Lb3cJiHoBLTX4ed/K
ekE0mxM0piuIcUm9FywEi2BF6RWNNU7CZrLhdeMOykRlp/kxGm2agObTUi71hxDr0HuKfiEZkkOc+/nNG4exD4EIRJSkX93FHsY+
PnT4IqGjAiNRxImyOwTzkjnUszVzbV1NNTAfuyNw2YD9DseKcwsc+br3VxK8gNxQrhNE/0k/cdQVHVahaOVltctD75n9WXB3EOtq
O498S24Gb5hgspFIB1igI4MeFEpTFHcUvsXBl+gjlpz5Son2YwffpM4xlxiHl2TzkRNzIcMnBtI0POlwQNw/upgTLFGgE8z0IUng
ZEUVzmFwzbaZn1/s4X/VYhsshFEt3odfnaBV21f0dhn79YsD4IqqCRaDwxSUaGDb0bRTuU4jhIw4BOk0BSxmjFbkqfeaS1g5GRyu
UQHHIeQDQB4LMA8yTpgLA7jcywbn+D0THLrx3L5ucbFS05VpJ45T0MEQOBft7wILKW/zdci2SPNWAcZgzby3AtlUwSBx7whtLsmI
Pg3MVY6IseVDiG8WfNEeRTJZG0xohhVjPlOoeNUQXFByj1KbZbxJ9FOZMKApJrfpEXWr8c/q3FvORvcgT6V1+lxRDGI2YIc7R7NK
gyZgiaEaH/L6ZJnerzSW22dv+YU87dy4h3MX6K9geCJbFIbeeYxYMyFRj82cLxb1N2pwIbbgLkdtgTvhAKs09RazZ+GeD2YHzT4J
UFISgBgaE/M8BIFdSrviTIvgtU21zqLJRjLX+7cVSso2BFaTo+PY+rT0BSHFYwS6IoNPFF4z3RIZC2GHTLxhZsIwGSh2oO40F+WX
ni0kAWgCYqNL5fVWj0uS9NZIi3hmFsYSuZdGbARFczQYtj5WWIC7g22RplFkqXhZWS8tWWxBC7VoLaDwNtei7cf+pX+574+YyHea
zE8uO3t3HD4l77TyE5tBHj66fozV4tA3tJ3icGUMkwg8rp26uNgxBJF50MsNT2i44Jyyik3adDD7Gebev0yTucKd1Ph0guby1C8y
zYaFQdIClTEGIcnlywxTOM4gZejePZ5f9NUN3Wwn+r576E+b4/Y+eLFCzowEO5YK5VSf3LeUNdm78211ej0e4d7EwMCpRlQqx15t
t0oyNFNufmkGTKtNCV8CVfOunFFmCUUS8ATxvkjUaSXaHIHwQBcPZ9Fq+VWO22xwoBK1wWEum4uDK99zhiaLz31EaJkro780uHGK
kW6Q5zJCU1vSq/70Jw8fjsefPPzyZP9hw4ev/PYPHP785pumyOnEut8Gc/BUA0YJy9JBBdyVAddxijaVpgWaLhS+vf+2bYkenRyL
4yJQxyy7Cfd2uh3wi6zUibDLG5KgLmosNvbVp8J6FuEe/5OP+un1WHPUX4/Hm496BWv5JerxoZt8XP+ofRm6udSWx1j5llRDcEwv
BwPeMg5Ngp9IzDg3YG2EFXo+b7EiwrJQg4YdQXxtBM1GmnDJqWLK1Fyhz0WVtkTR7AIYuweXxjpvtqgzC/GmCaBF/uKxcsAgBv3Y
hrgzh2feFKGe/kplMKO+Jf8EESZIiEx5nhCCXcgouAYGE6wRqil8NFnlyz+ZVllogIjKBRY/Eq1gnD7V5fHz0YpQ4oHG2YfOaKKk
e3bXa5/NxS6rPxrjKvFFAHlNaso8ySYi1vjqyODUzh1dknC4YwIZplvqn9vNj0m05QLOPnOZCU09Km9TIixOBbhff9q468iYKgVd
6MWR8B4fYvZ2ACICDcFhn8PlZXxFSbAZ1hXsu+gIKO482NTgfW6iYWN7WrIf0O2X7gAmsWwHsEZLdjB0y2+DTTLxV2mKoykaHnG1
SlysojUCyR3X9oPyRxkRupCC3rOhFm9QDl2iS2Aa3YIdLR155hhVX3GRAJi4T9qlxKURJMwCU9Rg7xuCrIL3AZRHEfgACkQPmJ5S
NADzjIrCtOboxHWRzXF5EeYDwavjAqZNhvCNychhDakuQVJcobMNdLhS+h0yaBchOreMxFXOgEFRBB/yxogLvHOMwjWiNjimeiE7
S/VcI2ToZpmQKb7abR8LONoyU+L9LApH7vDYl2iUHxdxEQA7jYdMYWNXDL2qX5jyN/Q7dLvvmTBCjq7fRvX9GKLSEfxlKhmoFaKJ
xNu0vNVAC25IyKIe+Qjh0k8w7Twa/QoH8/1DQTjOdTYMeK/gCuc+lav9yCAyqBs09nSABhAlfkqLNMRpcnL6hBHUKR3gfHN9dkmO
BqjZSUTMgXuOClOFTcWPdMTl3ODlQCLAQA5UFIeCLdHySN8ur4/QBfRgxm36AP8d8wKVJAliFz5Xh8OLz+4tmq5t59CNjtUt+1mx
JdfP/j+r03bX7zfmDghkPTgIkG8LyxjLEJKKJqsEWRn2c444O6rhMaeIsgtScs3FQLO3Lo4vdOOYHDYflW7wSLWFcDeKx5gRmhA0
3dMCalvNfikIdnWIsAoLLsDOsjYsJB22cDHpQzc+ZPP2cN9tdoeTJxX2eqCl82Swy6BpKqZ0xgLT4msUmBZo0j10YAEEHFi/PeNn
eK9MLwt1MXS10tNS4BYdD+hwaUnLxpCVRevlqTtY9Ze+vMs+Q+3nmJ+3Dyv/o1pZsBCGYhOFVktDld5LHCEoIHOZ59VQZSF63mif
8eoBwX13f6iWAdOplgGrWylj6GbYoaGb3J2bDo6xYPKU0ctVQWabGRLl+n+XrQpy6Zx+cHlWajmQi+O09Bu5kN9rrkM3nubvthtw
576s9w9FQSJ8+RSTYFyVXIkZLGgDuit6cJHJOjOHdOsYdTCE0DqT93Re+X4W68UwuplfpKmXpYwPdMDvSKuwDgfUYaYMDXlZgxxQ
TCZKY8UdaMDw/mMpFCab0tK3ze5goyjhypGH6muFrTmkCQX9GLNzaKNEdiWYBEnLK27iDTK1b0Hb4yHEYakx0DCv3w5xR0n2si6/
Wim4DUaMKMbOBYHV4N+2lHC4FzrZmK1Qs03e+wEWHtWtp0onJFqNZi24NAX3cCGJEbWLjGadyde9PFz40BdaiqFb+BYZuvwG+b/f
xO3fxH3X//f6BWZVPi1MEu7oWbWaJPcQWM8GD5XCmnWZJj9zovGB9JS+Pih4ckRCH+wDEbMQzz6pwgkI4VhEFItfozq+8rNZcC6g
Xb/8XFT+0uOHFVpU/s9dv6j8/16/LCh/6L7gEFlrou5ryMH84Xr0SdEkcxtq+JMIZs6zEjgqkn/llQ9s6zNuYzH7iEOgiDKmNFQT
wF3wx7p1la0YT4sFIVbnWbgng3/nQDsX7sr0Y9MIsiBtIetSTz7l4dif+/3DyEWAgw7sCnL8lmXNNnHkGKKRyVFCRMmEBEEX+UJl
s01ssGNy3q9KYefDyoysWtSm689zSDn25zGkpW4j3mGuOcC7z0Ed4ZELYhxWhk5iLgtLKey1FKLlqgFF0KBJRNVQCXjTPe62cPga
535fPcOhmzpTt23e83YK+5U3OODW/psXc+VNER5tW5bww9UFS2lRpJUpn39XSgJh02LkxpHX6FaI0sXOJI+sPk1eQW8L7mAPSeMQ
DBDVeMjZeEHFk4bS1bp4spQ17tzH9hhcUOQdHefuR447h4ojDCshN7sgPCX9YYj26euxrQdh6AODeYy0ljLeFW+p25aaufFsR6j5
S5jxSXlt3pRigv5VAoKCNZWheRRwyFmrIzD6ud2cHXhNDRCNvR6trIlSvM9L23QbC0FULWe7Oc8gZ+jmXCmbm+MzGVMoVlBhIvBy
8SVkTfZpg92dWG7k81DW3oLjRwUvcai5UCKAYenso2Icbnxfo+sPLkYlHsxJWrgnEx0IQYvFOtrglBbuY+i+YCKY3tEbi/CvlG6y
wUwtk0NmKF0m1XgOD7BBohbwYqTsKFqDTU1TJTsHmkRGeUtpbYp+Y6KWHUmGZwlaPCPBC9x8ZBzXOsPkjf4bJ4vlUodv7X/oT9/Y
/9CNNvobDpxDNt2vf22fQiHqR8qKp2A7EVPEy8mxTT8raejmGtHTIbA1VHIeGNKGEm7sJkkmg9eFlR3sTqybkIwmOk8ZvIUGDsaZ
SSkgWbGphP+Ncm9mpLndrzZI7/4Lw0QmhajxMT/2YhcZjQRrwKIQwtWRXOv/cX0sTHPrJ21kyoGVX9tFY2Yus7sIGQ/aapNVJGsB
H4XQnMDDYDwiiSdTsZZpTCjTpDWQP2VlQoNmcys5sYggNvr0eDy8eAKq28Yf8L0ebXJ64jbQ8K1yRcEoaolq9JVlyM9UmVb1nYuE
UHUrXKm6Zdp0/9Yl2uA5qvoGYhkZQ03AlR0pWSQ3542OuLFyW4Z/7bYMXf2hdWFwjyQTyhYxndE94VISfTVSlJcUpbQ0KZqjL9tI
AR0RLIuGoogMc7tsijuoNaxWrDQuo0WoNTsgGjGpgsDuR0LMxioS65dViEjl+S4E1p4EpWREhNzCnrtEaz4JpkiQOj0pLk6CmETB
jjQu9QurHkM5IkJHvryNhxKrr6lWV4aSRdhgQ+Bw+WI8n4w6PG83z+UZQt0DXedI0UxK9pJR6wj0gSFVqCmBQWfU+CyXv7AW7PbY
b4zeNX5vPzMe77kvS4QQrgp2vPWBVV3oOQQxa5gPZiBwVQX1xLs0IM43Dmu+ChOunC06SLbVMmA01TL6zblaBizN959G9BU9/w7D
GJ633z+MoZvrqA7db3PdrFf7fhhFOUpS+wuM95bi9fD69HxerasFbVdWVLUgmFV4zSsEIcn4a/n4UIXVHzFD8IKIv7N6RgzncRUy
UjJUPqyFSSAls1p65E9LwZ6TAHPTgmqQcrFtusoNTaB84biAimA4OhHov0xVIfCc86ADZrk7WBSKXHYCzMzWUaK/PlVuxtDNcjiG
33OFsJIA9MF3ggUG2zLhLi+Glza6iEi/CjVAlbIGU3/Qr48zSNvgLGeRs+vXM8gZurlmNnTT642laJTC9W0Di/KinEulYjk4qIS/
8wQdiEFwQyGZd43sz6vDY45y8jnzFO7t/coIqpRyWm33GSsh5jUyl0enWn5RxOWsyKRIsGwJCiyipWJdMbX4nNYtcngcUZd/3njf
1wgYuhnWNjgpV14lSKt92gSoGXlyc3ACMLWkL6RXE/Ak8EJBI95jNi/AB3eP59w36vtjiIfShE9CtKquv7SMKDJYIDmGvQu3L72z
piKWbcvAjo1oxFmEOW+KIMgoqEIKqNPZ3wtQJSRWZQaaowt/X8L/JimkBTmDaMHIDjVWBaRkieBrFRBTdAjmdCiwnkI0w4IwhYzM
Jvbe5rR/LVxEINDhJ1obBpbrf81sh+78v2lzfehjdzj8yAMfU7GFC4EHR+yFWFsufcPDV2kG76JoHJNkvngBUbvh7WjxGGsDO6W9
wo+HsyFRMd3kbCylqHd7ifzwtjc360iZ2QqGu+rTwpNR8TsuhSaCKI9g3v8HuUgSOkp4eeAu86Dc+W2ewcn7BAQ/hpIS1gDJtCzc
jSXHDyaAE59NltLlYDwR7Is40Cvjc2E87WL2krdtmWSaN7lX6Djp/YTD3gZIwPLApG2B8doam3n8jiHaVfg6pkKu+S+8v7P/783W
/CbNkWI404RZtLDGs1aXUG+klPAhn5QDCvL2XCkBRlIpoWo1CqM35ehoJrj+Wjx23GVhTaGfISsXGMWe69NaubDYVXMcunl2HZsx
m3hfYPyxNHAwAppnxBFyU1MCkvWC102SY2odLOuHIkVQw9ftqaJkM45MUMz/TjIIXfW7LcImwqbh4d2qnI13WkEn+WKUMi52Yb0l
qYi5RzksKx6uAouBtzrszUseIPEMY6GEKxCeQETFapssPuOpPS2eyFTkA6mi0IljsLy1NyvOz67qPnQ0Je3djhwpeO+MtwohZiD2
fFVIMSlP/s9vlZQoLZpj3RKYI0ppLenkuma/sI7zw6lqHhtcjSoJQzfHxv6zevRpsel1aJyIoE2ClQqveCPwhR9dqC3FQGoI4WTB
1wYMq9bXxbHwnPanc2oYpl2KOwEfi45G1VSXFJQGGU741NOLDSnlZ3ofgnYjAxyPzKO1GlFOaQqfnyS5YGDTYvDYwKJVMl73K6sy
/49TnalB7AQt1pGTNCW0MTSDwWzC4Mpw9ozGD7pHxGTSsagZOov9TEm61I817lMJC430fAhqV7wi+R1mYqtYz16q0hQ5LEJ1UQ7z
wbVIMGyyMOCoLT5v7E7k6DZNiFMeRhim7A70NMINxp7RWXmGPUvhtBngWdkaLqW8UB9vhCbF6AuuE4VsQIG9vtA2kfvFBZU1xtpH
+QdgQnEkHoPXmQklEmrc8QT4nWwxSw+5h0wpa3NxAmVfqk3Qxw2H7ge+qkDAC12mgJPp+sDGExIp2bTkGSYuaNzMg2wj59ul9Qk3
CxYswAs5ldX9V5nTDUoPS+G3sqLdvDEpWLI0aUswdZ52aNeVkHCa40y82TXWLaAhTb3zSgksbBMpmZkuWa4QJCLx6iYVEgxegDbo
JOWB5sTMC9QIuAi5/6rN0CsH/v4IwqHQGoQljM3OA9//YUuGae5/2piHbo49/vrDifi0sbYnOq6RE8+5QQjNyXDyJne1lnVlSBEO
NxZHiHS4KzCvaUIBgsVRIW5QeLOQgSCw6gTUm9XboeTH1XlP7CM9ZZUulINmF/65PoyX183zuIoJ7MRGh8KqMfx91hzroTy5Wp2o
X/3xbYXjqhdlgIZRwjyicGS1kja45FVCxnzlvPVOS4o0dOnTWjRZDofKpa0cwNC9fPsIZjkUQ1d9IBKaFNSK4brzGPipX7NoslDx
e1R/JxnbDdUClulzKg1TRomWjcwZVHmv5Milz6aglGx/k1HrQtqFrmy2yHTd15xD3uDyLN3J0L2zJrOv/3r/ZtD/0Gy+f5sge0Bw
28SLl+VBFk3e+nEyZxC2HtY/+vGb2aKdLBtQqW2Q5yoe7yVQXV/etv7RL9oPgvf+WLSHoVt+FvfdU392OQR5vAKMJU1DaXuuCmVN
HrXC4HQWJVDoMRAJ/ay4JGjKXcAxFGk9OyR68p76c92AN121iKFehK3dP/VFBkdJGXSRUShnWxl8QnWFMJNN4NSzIIdq1iRMjFdp
jgKMHtjx8PkrDTq45u2kc65thPMziLaNaCuWByNh380JcHPgKo7hlxD8UIlHRUjNStAY71QcQZ+gZY/klUoiOfJEtKf4hdvE4/Et
hDtvzEe3cWvT08oLrBO36UBIrYg3m/N0u4ihm2c2cMUcfvVFFi+7U2AsSqWQeB4R02QJelI0u7Ti0/lwHJVtjBB2LlJax7QHsFbh
j0JNkcsvgg5GKDYzdrHpFp3BpoMJlND/oKUQ71wjTF8RnwToQb6/OIi60vPQLb45hmNhXMBSFo1dKikLdacey75KEOpY1ULgT8E+
d/d2ykwId6XiBAtrkMRKTV5q2S/CM2tEziEOaag38wiaaURDN9vkMFz6iAt/TIDcEW8JcwU9AnaChYOZ2SrA+0gTPYxIS5xxeGWz
B9nw50EfS4k/rrc7pwLGJEikkOMG7NenDCXgJoTxSMUpc846WBkqiCURSA0CCoPircDyBJstkfI7WZj9L+4dEcm/p9+jRQ9fql9y
pzQWyUdf6oRqDbYAZ3g+TOmGBRP/rp1wZ3wqBy7PmLueTmdUR4+fl+KGwViT9NtcfSwbXZB7IqW2zH68kBppb+XnfuMBtG6XYpKE
jahKQfev211Q7nNGK0LhSsMi2AZDpFPe5PwXzlY4rIzMWeRtcHwzSZpvTK/2k6iWNHTzrRSCSaXYuPzOBGxJTAoNXxwqboLA1+ur
iss6II4EVqA/wVXR0hgztuaXFc8wiMKTtP0smNuAdt1yjVFbU81+Vfw/K4vJk/EnI9snmG6W1GMEe1w0u4J1b3MFQaZYoGli2INd
ETSduAPNLvnfsZwcVtjZ8l1tcFILd/N3imUnkdArOIQytL2iyRodMy+CAQJgTRu5H7N4OJ452gatvy314AZMceYcAgJRii6Nfui+
Zg8RRfcrDqXl9hnZMZ/iuAnIMYFkp0rSz9fjz5Ctl11yum0U3EFECClpVvGUt0SaDyerRtIGB1QnAMZQJwBmUSNg6GZYh7TAKtfz
EVJBKBLJn2UT8EZNLBuUv6gYpSn5JZVoWQIIGiAYGA5JsSA4VbqhEW5BZ6mvAvq0XzPmHcpY2TBZrIWvT0Lkl5FJ4TrA2JjLVmMX
x+Depc36pT+ubbZ0Qp0CbycP/4iC6TVvdLY4ikmZam6XNnQTg2J3YPmj5qulQmboy1LKWxOBv10ClUmXKBUO+BPUNlreciG9z/QB
q1RSRRZRxCiDc2EB/6mmebIUIttGS7Qs2qEqGq/UOc1WD+tzoXCXQt7vwCUdPazfVqcqGcYkRTkVUuANqBoDnJ2Dx7jJw4WSYx0+
gg1rbagrM3pfUP0Yb5RNkJOXX0vHURjuhPJhHgm70JPTkrw+tvCgDe7odmJ9+J1mWD1EFLPQc1d6SuqB4JMRNlHfgHxGRYKB5gE3
hEOrK+kQ8fiyovj7tN3/liMbut920Ybui877S98H+zdUalAYqvCxo0bn+cLQcXwbR8RiDKEXmlbB/4ssCza6tN14zsWlujgfVjiT
JbvAjwxnkgKHYoWJ0ojmRak0Sb8391HsFQwZ/1zRBv+LDdFmE8TsnFgcyE1twaXOM6x3zaRI0pWvTx9JAvvlVneDZ+S7Fnbolj06
Q/edx8bFCUsEVXlH8SZAXYlrnuf9l22Ok3OIGVMprSJDiCPkWGJ6zK2cIj6TqUoTmCGj8SS6xErQrCbiBxouV+4rC/OS1xZktKFq
OnX+IyytcqWwCEQYvmXsJe9AcMVFqNVRFzvIlXu3Uqhmmi2LqNdYhEbBoGBgF3LFpEviy7rmdwr3DTVGyzfBZ+j6nZnvD+dR6WBR
XXe18s7chIdzlYzTdlI3wlxp0J5Z9JYv876Gr2JYHx9ipYLpQye1/mO/W97sHh+U4rTGGkFGj0sL1lPzUmveIDsGk41URZ1+0Rgn
uHdwOWkdERjDrRYmuUTBYudOcnS3NO7AKMHzciD48JjQXNvQs+e6OfY2OvE/1wlUyiVQ+VX2Lr+KK6s99ZPq9Mz92PkEmpwluwK1
BWe1dEeb7ks6gaks30k/QawxcydD9xWbMnRf9eFs9+ce07vCleurF7WSrOUekJZO+lnxVfHVjTK1drCFCR5oMFMCwbO/wGxPSIsG
g2lskN241a93FC93UMWUSrJZfNExQXpEn0qHl9LfmUeQYBJx60GNCSelPYSJeMYnqFBJkYGf0Ix+lazakmsGqq9VBpbr4GShVms6
CB7QnJwyY9EetV0a1dB90fra2qYU0wtOY46swlNUa4RPaZRuSKugkzLDHP7KRP0JHslSzcAupYW61qD3OceVHdz/JKXyWkgs+HQ0
b1nBd97koxGnVYoyApoqtCJckaWcywslRq2RrQsE5TobaqUIJcQZNSSkeQ5r0WzjXcOpZiBD91wpATGXH7zDwjsN4dRImgbORLg+
pprSkI5EcjGiXQbr3xnMJMV9CAYVvYjymRtp0GPqQDLj/q/X03l1sl5UP3C7ynCo4IfQncx02rzFGWFvvkA3uEuhH+TVVQLMB7Ba
dKQIw49JKcNUiVB5vMmUafgz2FhQGIkpeU4yUjQS8GpQ9uwzwmIWNKz9zeseziEuxO2LsMGFrPnzqt6Hrm70sIXPr2dXHe1MJMzW
BvMXMxm4Dd3kaE6MJbQhU0z0aBTBWwYKAxiDiUcYekq6mZL1bjcWnSP7+/mHucHFWLSHoTstPQmTvWF9Y2mAG9NLmLu2CqxBrZHv
T/mi/REWApWk5SGGF56wMpMVnzEu8JHSNnuMpzko8GWzJIyZkS0SRpoQ31R/51W0FHVP0IcYhadOsSujy55HGAe8mwEtzps4L4fj
8TAUiSlT6/DuEiVhKCusShTSqh9qJRyPlRLqZ3G2PBo3Sxi6WZYTDfPzGQuPd/2vfjcZOVOt9XIYwDpanqmi2fHbgKxpeOVPS0Pw
g18zSZprhkM352r9s/KfYQEHZH+P37RDZcm0zaIlZVcOxqcFwxzr4MgrmioWqRNJKZGSlaRsKu/AFvE7VDOT3IqPjNP4j0VC2c1H
gHX0Di86l/SLHCRNWK9drguDogQ2akMFkkKPKM6KZjejXQHz1pBo/iCk4UUZpTHKM3g0l/u2W1D+sLB8hAo1LKHHSV8KHGJ4frTT
jpoiYQMUV5MgyRGnZsSpB2bfiJUU/nx7PE07COfuy0xqZXtcvj/Myz9+RTdfNJuzzfZftpuh+6rtsVWraXrwRJln8oJmLS4L/fTm
mRujwx9urDZWreQFZFlTUI9QTo0UzDc/1QmoHMHQ1c4BQ1xFoSG/wxoGntnBiY2GOKamNBwJyFnmC5Kyibow1kgkUS0Kpp0ORXh6
XBqlG8Rn98xNjCaxs990eEP32w7Ngp4+vu73b8W7zZOcl5L4rmj1EMJPh5Iwbaoq892CTcdwik7i86FSDBZ39sV5/bwUJBAxkqrk
2FLTvnIsj8dt7/HB86QTxSRVQghzLkQRwcwbreez3+0OKyuvXppxgaLEWlHILLmtEpJA1zQJ62yjM/W8aLIvtIUu/oaeYRe+peeh
m+sAvO5NYol9Z22WhDVkmAyZvXzkBM+bE0wfn8ThRFk0dywsYvA3ytC8XBSVXYnwv8NX5KIWJD4VjyDh/+0zLmZMflGMOyDVsXWY
tkayTJe6UyBeNsgkogKpzai+15JWKgn3vI2/NXm+Idz+yP0sTSGUzMhB82CQndHz68t6P1UM0bQieywyfSxvjN8yCqsVhU7Ol3oh
MJRaIUM3y4QQZDrkTrmjCfuM8U8dkoji0cOcDhIhDAyL69jWp8gECmeUEcyxcRZ0ibtthwMq9SQOV9HkMlSOE0DWnxTy3L+tjod7
m46UwQIpwlPimoyZo9EhSU4X/G0caTmCW9VRUoD8MUwTjKJNsHzkbT3kQWssHmy5xUCnrQvgP/b9LgTvo+oDu+pA6eFzF6ObIG8O
lU3rY56LiEmG0at9Tczf5Ro38G/wRk0dHpFSCqiszFi3mImUkpumh7uBv/NBXiHjI+5Wo24tMJt2l60DfgHUV2608uo65IomPDYJ
uOQUe28g/sWcTzuC3TZzvyAeNxxWbWN5HxnB9T4e+/6bZ7mz2f83zzItFQJ1XnuSF2YYdYJZPWq6Prahm+UogRK/6ffuJgswS7qR
nMCT3jAKZg6fqGIufhEVeZRWLWvTbfr9DFLmGctpUy9l6OZZGTAB7w+vpurheOp3j/mTy7DKj4r472Xiz0sJRZe5P02ylBnJxJtf
9PLuAEJ5KE6k1Kww1oeYLP52xnDdxankcQiYCOiqCKyD+Ok8zWpGz1VSMaf/TsPhoE96CHW812vWCO/Ix3/fpI5l+WrNpECFQ0xU
Rn2uBbt9UlFJUUpFqHrZ3DzfxFuAPlUHE2eybezF0O/+ffv7at3O/6ZJDd3EVfVJkuTUqQQaLncmB/oWb2ZQHrrpa/zPX3F4HxAc
9qVIHoRvxwQmDLtRmw8sb/NvzG79+vRcJQSdAu9Fbsc0NdcYbNaP5/64Pxz2Uz5CxOeilCuTaZNnKOVNzgl7eFgFeXXSNjiwWhH9
sXoUj+e+VgQsRq2IGZbzuK8cxdDNtLU2aXQ7cmxLpYW5t4wTq0j1zRsd4f3P13O1FJAxqqS7Rc5ggtAuJTNIkncI/Ergh4hGRkCD
tfyVQdr0Dxw6SO3shm6OFfpnBXu9LgrM4GJksY6uQAzIG+3dgCKKBA2JCOGkFWD9Mp1e3f+Z6iFzRsA7RT1MoMO7fko9KYZ4Ff4D
+lcDz4dCtNyL0i8X5F7ue+iKBZp5biYu9bOsRbuNRfTlzSYnbQ+TpS4NJsy3nqexPBsN5yTQbuQpyqhEYnAQM5hFUj63f5hMqpIY
JCZcaN1a7qyob+RNPkFoezqn7OaEkhbW1SX3F3h5MP4MXS7Bexa6VSNQ+t1uhbh8qfwW9o033jHTiHIlmCYKVARChbDejbSwn8Ic
cEmMYyfx+kNHy/UxdIuKx+t2qkAUa35QWcJDjpxYBe41Q3I7QoSGbwEDGqVDALEWGZYjcSEbp2jZm3T98jW9mU/LPQC+rgYdwaCr
Kgm6MJGlXwGWDrN5NeGEyLbMgGPwh5EezB3f172j2MrIvLTIImMZD1fR5kJmljk6IwUzicfwpZicdoRLuiQm4+IAtVsSD8SUpfg1
BNT0hjBjdLqyqJ/rb+gVZvzlvQ7dxG59Sc/W4VjAekLPYC7Ba+ZzoJrbSc2vUZdHNM+/8hFwuElJyunwO9Kqbw4+BTRUr7WMKcXA
MoT7gF2sYowO8RYfSwO7pQw0bVKjA7Ymi5ilIyIvJBQTSpjHa5pdEnTgwJiiigpHHH5apInWMlOB2fMDNZifHqN1TFvz5I9ZM7SG
dn/UiIdu86cNGeHjT2DtTQNmgW6sEyLS8n2EQcBt6CKxJXWbpg3MDpmgEXaVOcfByna3fGdYfH/+im4eJ8vvZ+/mdO6X72bovmp7
kPzkv8+T2QwRI4MavvJcUt4a+L3/KsnIG3hzAj5+Iy6L+SAfuckihWHXDnmDk68VMnRzDMUkZj6vf/4s8jvRVgilraOAdN5qcxxQ
Rpkq8UkpG5RSKaF2JkM3x2psT4njtsj+gmu/aQM5NSLBJI5b0B69WaMxCl4mhsH1jxxtDlmhzZO/FANb2QCQGoeEs0nW93Csc1eC
AD0vBbPLcvjyRofyHfJgcv9JmWVyPQ8lSTAnmM4fwU9TZ2LRlKCBO7dIOgyCmbCwXkLBm4YQHR9KiPG5GQQeyxytIkkQVIrzmE2X
+W8IYv5EemjWpvmubyVNaiswbwEzl5ipC/3IQr2buZR4ftC9r/w/Og/2oFJOWOwzoaNxVKzoGuAxRZTEc+VqWM0nBYs+55KjiiPA
uAqIDvpDSw6dCsYaMP09s7u9BWc/ErOOz1apnNe7H3nSKj4s3Bo1GD4u3IaCeNgupABNPwyGQFs2XRXvCWvIgfTV+mltM36W6QNa
j099lrxRKgiMMq3QNDQoHupy8K5QXOHmIoYrHlXXWEtve128M9AVj09ToGiYukRgR5UJWl7uJK/aawRtQAGRcLXwhouPjAEm++1j
eF4fv30M7+64gBdJSdG0jfWlXxhEBhADt12iuAZYHdNC4f80Eu5y3qCX8drohu6LjiRmvx5epq0y5hPsTfqxGiW8w/WT4OEU2oqA
vRACLkZ4GVpXUntaIyjf8/b0Jb1hRyuc3Zf0ZqITML8v6Ayukel+hJQxsUJc7yelJ1QtGE1BJcxgTkZNWTYb6HBcOIdcw7PyPQRa
iqS4zQcmBiv4BQs4dF+0U+5Y7Pr+Zw5AKxA9hLpM0zKSwuE/hhxEMROAK75h0iJZJJiMUusEWHKMeVHQoHyEZONl62u7YuhCYgAt
9FhaehyRUpgL8RVEhQ2odqAWeloEZ47/6o8r7GfJXqwF/ct6GKI9Uoq51ImFRXa6ziLDRPP813Lih27ZVR66YoXn38YXpPg9jGxb
dgcWLSjNWHNFQfNm4zRzzpjEi8tEQ7JMcrD3MHXMQl8Qmlc1sRSKIlB+OWyebxvDC76ajuk4ATeDKwIedFhOgrUUIzyHsrm864hU
lKf3TFLfq5CDK0Q+M5OZNU2R5mmYRA4l4gYnIiFNySI8eZMNRZ6C8RJFMMVpqD5tckUnb/MMdpZJ1R8r8zswPOCHugErCy/0YpHy
Zp9ZYq7805QjokzkSPKS8qZI3u3F1QlDaNRtnYihm2ksiO/8MMXFxJDAPHG0JLAIeVPEnENJNWI2XY2AXAdCBy6JxStlDkPe6rgv
HmoGP3S100e7f7cbUxwiOCB8Iy3Y5YiiIMUk0iY6EWJJa5qAEzA2zR3geHtXG5cSsmw/p+fD684l9OWFE6Wcaz0lx8zInEUiWK8T
hJK3SBq6GYcFJ+H1eAQhcJGefpQYG4w0jjsJtcuRXps3R7+IlVgrbINDS4WgpsDATvW1xaK9IiSzKkjTgnqBOHZUuB059vtl5R/7
BeUP3UwLjW/gz936rUjRJBTjuUkx99//j7WLnRQuCRNUCmnUgBFj4RSvzOtpuylwLUAjIqDRBOZydbGXjJwMjSbukwtF6gZVSPFJ
JSLgS+bOOc7Q4FCPMlFHnbzXf0iVWJmZVAnadMuv+AZX/DtWG5+4zfd0DBvzHR0P3fhIfFnXX/LxOpusgOxkd03LUCmnLcX8sDHA
BWYQ2/qVggIEEYXB0gjTTG47jQU63FqDGMyIarHv9zuGsOnKrsUdJnY3AS+ZX+s6AK5q0lDBQmJ4O8Y7wuxXjqnXsjVh8UvjtoGw
+7fvWhfo8Xu6HrpvPREWhWF1KrlzxiXx7xfMOyX5MYMeuEkIDKNMcfikDHSl1k3Fls9Xiqhfz33fP0w/9mkVN82J+vKm+NgP65B0
dLMgI2MC0uszUjYopUrC0M0xl+ftbn3cHl6dqyNWEEbXiuR4FybOm7ypyDkNAm8Xh0HSbc2fP1sC+1v/HGZQ9efWNrz1z3c2MHrr
n1euPGzd7X8+dDPsvkX8mXC8lQko7+amOHzpx7NnBUk8KwQZNH1GVOaRLZqMEPOW2LFEfHmESRQ+aRbzGYr3iGhPYcc11gCHpDmb
vC8Z0U2jNeVKRBwwJz4D8y8FXezHocedFx3rBlekrocQKECi+iwt5DKd9qWR5ZhlihP0rXuvrrUktv2iCzN05QYucVD+QURim2EX
+cyRnJFieoFAgGYEjBtpn8UvXKKdda/5OjYt8iKkVL9lmMLFpKKUwY40V8LGqR+r9O5dc/whflUKtDvV+bvjctqXq7O5VQCWQzln
6m0ihq5yBIiq/fKWow0TySRvwI7TmE5VgMTljb4o8/ATSzJPdXKcEHsH3ioGXqW6cWxwHHUCfp63NwvIMao0EYJG3LIp12z+C3Mm
ZtkN992t1iOtj0iCGH4MzBkhJrM+81+4VLt+8wPThzf9T1++WzvT+y7Kc3kElRIR6OrnPIJ6e4pmEHTczCPoaHGz6s/X3Lu4Pid5
Wu9n+pZPWtoalLnd4fCjWhAKWU3YTJ+TM3TVImz1rS1knKhDxyr9WA4+Kl5ko1pxg1U2Zl7WSW0o/BdZyU72tH4pYahn7+O5Xx8j
4tly/WBNK85n2V5MFUABvjEl6d1Okiz99XHJsW5wd5fsYOiWX27Qm88rq9ZmgBSfNxUuGwPB3sorVUZSLvXhbIrzcqM0BsV5yVV4
xlRcm9x2WxaoU7efXSLlzUIwF/zX7RKqklGzu5swmlokpGWuSqtmggsPz0XpXVZGmU2vOAPTkilL21OMUpoyeamp4Yi7nMceR4m4
qJaKiVBFnR65O5x6xCAfJ+rRO/gl01Ii4QNneV6RauF/8ExjIsWJh9OKwAQZCcv2tHIdTaTioVrbGr47MJmZvtjLyD4GS5vA/6Ua
AbeZbK6M42X90I/TbWzKXEsDwhubwCotfhHSC1HkLOI23XySXtYPs0gautmmZ9nofzpkpEuwfAWpYd7sWODxr7M6ozqBhx/rtwKO
Cn7ASKMcPozKDTz83B38phQjHiL4HyV8aZiUaHJpw7eO3SzYyaZbWj5MYEH5Q7fwAnl6iBGgC/bUwkXSeJTH9nbUlvt+yiM8cnt+
yLV839dJGboqCbfygsCzghBo/cNUamOb1lM2zdTlAXsAD1jTKCQxmrj0OWLjBQdsG+5i1+uX9LjBOX5JT0P3lfO67x4Px/cARdkd
RdJpxT2ae1EGgBA8LBAr0DHjI9WgyUb2FxcwNxLAgDgW+d+gFmvuy+HIJCxQ/osEas4KmUEcPlu/egcLXboMRlDM76I0u4fLSJqs
2FPwGOmo8bGLiM+XgZuP/a8lOxi691Zkxk7gWGDBwFTJMgVrShGmER3QlKYXDzxiHhv0TAK3WQH1iEw6jYH4FUgXEA+Mlb5cN0O3
eBeWh80Xm/jfMgQL4nCcXelbrmDDveCzYGWbZtRbs4aBtaMQMYgJ1P+jEQJXvSC8Qcd049NXTa72sD59T+8PYE+72Ev2zXO4GgO7
RFlCUjQnOBZDv8sIWDEJTEd2cfZRBAgNKoWIRVU2XQmF5/rmjOI3KH4h2UO36Lo4ZWRlkwwiQlZLJJqsxIHtZMqZYnBXezpjUSg0
TCkJmr5zkav0c+8fpi905CQ21z9teZbvUDQ5PedwOk1TYSPkunSuZ8JLl0/W6As0UFi9KNRMDnOImWk0MKt6MUM30+q4ZLLzcftr
u87PGPrhAgxb6cT5z/gX1qFtBOVIgzeJ2nQgaAYp5+McUuZYnKGbbZXxew9YmO/DRjqMyv+M28KXb/+4QghGxQJxdpbmVADmvIOk
E+u++pf++NTvN2+Tp3qER3HBy2dkBnGg/R5/bTf9aR65Xto719wn5WFI+DSPoH4CjwXxiQiViSmPucW3Yn24bn7NM96nfv8V450+
ULN3c/y1nWdZfvl6jTpBQ3fpe5p5+kM37zf2T34ZvI89MzZZR2PLbgIjqFqggcX+KxUE64nA261MvUXXZP2dxiBbJJo2TnsqRvXv
EhHqNG0Ek5Q5393GvNsuscG6n+gdskg2WSF8/vyDaqksvjcxtK/lEBWlBH9kYg9KReyZwXkiF+xnCE7nGzs5vx5tYFuBXtwoON5g
KhrkhlhkNGr6yMjseV15dT1JSkGYFW5NTgmvmeaqCFdKFWM5aup8CcXBam1BiebeLeLIAU7eAbRcX8iZl08IOeUUrIyDQzQqycVO
PkNrONH/3mK9fFv/5SJ/bf9D9zX7DObU/nw8PLxu+ne4BI3cBqYc/plEHc9+EQ5rED6LzE0HomaSBAObSRLMbyZJsFQzSTpbw3YG
SXPt3dDNexbuu0BnHIJgjMETa2lbsFRx5CWUjRCUMa45k2wUBhOKgGiqGtIgj0zk5nK8zIt1M3RL92BjFX8VhfdKSkmRRU5R0mCZ
Wuo1LRpDeiK6/HwA4jZRfyduRw2DFHCPNQxUTSab8daXvwhXixtM7ZyQOuKweyjyvgqdK3HNSyx19uCx4iPq2PkQtMvFetg9rEa5
a3P2YDP8yjTBkaB3+7CX0mG32BCH7rlfUPjCR+QfdOSa8d+gqTregU3vE2xvlWFdyk6fv1UI5q06v/KtQoauUgBaDNtzboe1SNBl
ipAs5GkWXsmbwolHKTUyzOvxX4f7LAwAN7LwgNBkBB6n0P+uQTnDciZWAq5o3kAz6JM2O815/O6LCMm8PWy6ZWcwdEuvEG7lGO2C
3il4B5T2UTUlquBaYnXwNMcsRf5QVwFKpKgjVcXqqcN+t92PCis+Ti7vyB5QyLiG5ZNi3J+u1sfaAVkYK//3FaI2Xe3qgI2w21ZK
gPWtlVC5DkM3w0Hx1uipcnct6cBEUYlBiactaGdMgm0qcvpvBS8tNZyPmBCTpepyAv8Jn7Ar69m/IYlJiD1kuTVWnGbaA8qMQK2K
Zp+Xa6XOIg9O1ttUGjEulnr/bht3lFHotXCXOYOBNbabtwnKjNm7Gbp3lmb2ntyLej6UfBAasUTbAGnM0ieDYtlvy4RhlWBgVGX5
6PD/t+F4IqWzCFBf7/tFu4AFs2/Fcfv0fB77eEgjbaomIwU1nOJMuSwYLCxJPziR5XnaTwFemOJyn01+dPtrRGxyLFjIZ5fh0xRt
NrsLZ73ao9tqsZnDFq78Mi/WDX7Iy23f0C0+gaFbbBcqzoc173NUHoV1/TZXjig5qgzKW51RNS6AymuErhcQjQHETK41aIRKUMyZ
IW32HMEThfS7qgElVrbiOkpWzGAuMKHm72folu/jvnt4fXmZgjYBaZxJuOfbVqqs3Pw/41YH27MywqpFodv4JZdCDT1owz3gFqbD
XJKS2vceS160SO5p8/3nGSbMtlrK0M2zaFjrUbhXKRIIM3jJYdUaNsL6UEiOk0LLjby43EGBOx64pNxj6X6wYmL5uby8nvsMSQcl
WdxSZSPAbXlv5a3u3jr87CdpxqXmSMUUudmzmxkMZhFIHcoETg1XcxJgpg74ot/Hquwl+0Jwiy/p5ktWbui+aof+Wf3qjzl9HpxL
uJYlpYQg1XaW4pk3GQn496vH1/2+Ssr2FM2pBGoKfkphnqRFlo12Mkki/4V3EQb0l2phlvbc5joU1gdSLLWUc4rFFMZpWPL/lb+I
CER5dkmD1yLYL6LREpEtU7Uhb3NZIAjde97aBGBf3AzPDXdQjJjlm0gZtTkpW5/8fJuIoaseg11dd0UkewXvXkvg96A7EEqmChuL
XwS31fbcv2TePkxoD3ARmmfc9GVjat7/NWWKFzbjdYPSmQnvWPafFgc6y7NVqLPH15JseQCkvCI6b0oS61FNy77ZtOZaiRFIaNHs
CuB354LpJme2aPKx8LTqaFQnqOCAsFCaEgND0MliXWy6ZaXD4BeTPnSLLg0elP602m0fLPSG9RkbSfAjsIfAgFM5JmzZlACS2Qy9
W2WYQayGw/FHjRT8+zRD/LMSQNNPlwLtG8Y4g7WTtvb9wp+npmyDWcwWo0BypR1vZ18zMFifhQa2s/gtC0iuOhPour71MORgZA2Y
aAnfX0lYkrfaup7D8Vt6Hrq672joio95xu0cutqv8+Xwy6ttaRZAA6uQDHLEWZk3Z2Aa71TPIhCMEEmZIx8XyJa/cKqbjbk9vpVg
Jp8lvbnvvKTV4OoE68SZwNY2k2NyCBJXgkrzfv8zbrXXUL+vHQxcRvULtOlgcWqFDN18+/Xw6sG/ctUr99ZcduR4p1NfJ8b4YPra
oZhk35hYHHOcMLmTWoqGRrWlK6do9eYbFiJHZ3LkZm5IG6mLRT4mqtqEWTHrhYMiQqzbT3HapGgjfxUwIyDb8feYCGGhtKaNYdq+
gMlVGJka1xamoy3/sipSAvLGDEXyPM5aapRqoEtEjFUNVi4WxbRZq7tW0LOT+3WaBl3Fyvucs3hl0RbyYgZYkucxnHkD/1BYStEQ
KVR+jedNribWSBmDs39KDujV5+dKCTCSKglDN8+K4JFZj7JKm4bDw2PCydQUsRQnL28ukjgKJbQBs4prQrjxGZb5mEWz3e8eXkCX
lFcjx3wO/dpiNNwuaNOBjFoR535dJ2LoZpiK8a8cz4ZJ0cfG7Ldnfk6Y8CCfiD2WFFkXbYHt3STtFOgJt4g6rjc/wtlJ72uJLJUu
m0mOeLGL5rjrTl6ttE0HYmqFDN1cw7nv7kHQsD4+nCbhPTTHcvfwgdORPilBoTXRKvh+RREI1ArUTINQQKkMONGot4ZOv6BLXPHh
S/qBKX1BP0P3latnKE7XP/qS6bmRTDK4+5VQFDO7y17SVncFH4/b+11fkMw0YNLIFEc6TREvGiNYiJNVI2nT1QjwjyC0EEpkAkZU
aDBFqyvNPdaNHOb+PSM/2ir9W0c+dHPsXOC4XZ8LMUJTrLEgGuPgOepa0ejQyNfHJ3wj8IcOx3pEZiZowzBHlFHe8FH+eNHsH8SI
RT6DPFRW/VBnEbnpnrb7mSTBqGaRNHSzTnHo5t1TvHJXrz8npXGNeTOCmGLEEWtK0RxTTNbTcN43iDPklOtpYRkVX2m4TxD13fer
x+O239vH5VYgPSeivOs/J2ToHZLgbQKGboaJbFfD2nKkxjNC7ihlilFB4WJsmeAlNPKo2WcyPh1ySfBcg0JGqJbu3zb3OZWt7gHc
e+DbKklgc84yMyQW288gZ+hmW2qTmPpyOO7ddZI7fpJSdYohzsTPmjc5fdWImXJmfUYQOuD3tSJgJHUihm6mVdlORrpyN/dlD7iP
Uv1VJ+JHQEb2XrQGWYd0E36afwhlq5+NvdutDHaXpH4QLXmpS7A2gHM1iacfiTnTpEUZMhhSOAv8GDHNDRQr2rQNLQPZTEnOtFJE
ta0qlCGqqWBKEwG6NbM3VHDyxSsOsfcMAZRRvzMEurwpPEYjVeozIoau6s9xhfboEM2TPMBKJTzAy+eAnUWjOwqnc+FXtdtC72DN
NOymRbHnmC2eOxkpJtKGoM44fQKVRvgGWKNtmllIRi1TOKd4Vz+cc/qwPpduVorgbQSsOAELRks/a97qzxo8Z/eHh3FciKrgIDGI
glnWTN7o/Mfrh8l0NPP7hgjWKKs70Ax8qmizGvH26T11+JOSUBdGaXPIwkXHWU5a0YTCHYMWB14Fl0QVFnSD10VDJaiOWjmAtDmG
i6TYT/Vihm6u1ds62rT8kEmZ1P9kj0jeZET8CAURFUL2h/Pqh8ubrxCzWb/0x7XJmShT/G8IPTujzcisl+UGNS4M/Hws/vhjWytk
6GZbpM3r8djvz7u3lUmyKp2ZoNMRuHlpC081zep7i6ZIS+EF1ohCOJJdjYChm2UcLvlxIuRIwETx0KFNSaVRtEZQ4nCEAmGkZgRM
SSUlaBus4SHeOGqJcFpe0s1ywOz4sb35r4euegBG3dv3Qx55JW3uNc01BEII40I7YpGszoa0GnmJGNyP1CWCgfAiWX9W8S+HX0lg
w+lLsgVDqFHaTnUK1az4RdxSK69aGlg4v7YzSPnlQj81UoZupkndd+vdAXGVtzY+m7CgyhbsEQP5Avohb1Ilt2hysa2nlZFVJ8bE
otZVQjCJ81AnoHIEQ1e9EkPtGCJss/mQAv6yhW0OtBltxvsMzxfnCAAO54Mid0FEBhBNw2SAvvChk3HCQ4E48hFAkvX7qVlY1xDK
9cgkqY1UXOIlSIWhCkGP1+veDhpsSDCGDUUvLIxP1lgHz12aAwRiBMdwP0PIsvTlyltc4s5pZeRUSdnuVw438UYRQ1c7CCQYr5sE
Mnw8HKby2SWYb4gBhxkqjGTVm0WTPQXPaJH9FQ1b/F0DhimRjvduCsuu+IV//07n49pXO1dK86JWZoDVAjc40TmkbJ9mkHKywHRV
UoZunpUZuhl3zVwCyb3iLgXza45E4v6am2Ivy3/hrrofvSXN9bAtxGSFQq+ghZpKoRxJv2zMUlEny0lGpGnXaNU8OTC0T9Uk3Sxy
eN5unpO1m0cqKPvPrwX/EhiogkeagikMyfwXVkHs18ZlfXgsHx+hAjEFMxg7iaaZN9mSxMfVbvvYV0pBU9gNqUoSBiy2lRL69b5S
wss4ze5TEoZujrVApWDvGFI/SvdYNEVOznWtFFt39OtTo7mRfNLfEKOCRcEQYphxwhRXsvQ+FK0xE8nzziRIVFJCfyJYAjnK87g5
BuV8NV2KaqUI10joqDQDvbCUVTa7WPP5jHWiD5N0GLyNjKyGnSSB38mb4gb/NYegw7B6ed08zyAKxazcLGcQt95ZCJM8CsIQOUMQ
1RrwzTJnvWi1cl5WTlSVIDSvjpUSdkWezWclDN0cMwHdbv02YmbCn6Kb2xkNTZOnWxdt7gVYn2NSZ4Ug4+M7FGAkWN+NPjOLWzJV
qlz8wt2fj6/7LPbIGh7hj3Q7KSf7RSDWgG/jlPp7VIrKonBeSRLHuNk9/xPU3wVt9UdYrR/7fgcdlbkXNER3MLVvYm75D+Ld4eVV
Shu6mQQ5p5U/lcG7k4dGr4ZNDZXJy+T1UxAOX+Mifjm8TF+wn5Xztno5vFQLQtfXywzD8Q/tunhn8bFmrkSEkPKdLVqtO3S7KbM+
qedaNKSLZV5S0ept1l/bk08dvDmF8b5zUgpD+vOpkCCmUgKMo1LCL2vV3Cxh6OZZ0wd4JhzBhQ9e65bjEbBZORKjQdnVVTbHqrwH
x2Bxu6Chq5fhWc6PVkOJNq3GbFQadZA8KF+2upt9PfSnw0uWy2YQxWlMMklciWVTrD/b7vr9Ji990prCM8BAI6VcC10mdBetqUV8
LnzAWrVtrkGXrsTyF67Q4i1D/65FE4d38Lj9NZV2oOFXsB4t/BnYvCzN3Sub7KlEOQiPjrnyM8hz6+bTjbzDRCs4M4HXnk2uW/6L
6MifIuSCX3NM0dOwOILQEm++bPaLdsiKCcdMhddpDM276hHobkYT7H1Ol79PNCL2tpaKDFagTTMLyrbgL0AxFUKGrlKA8X1MeMc0
QQ6mmPw19u2Uv4gK8LbwI6vWFIVK2AgqOC/08bI1cvycxyXQN4iKNZmFAQy/V2DWJmGB/AUoW5NvzV5xafqmoT1opedCL66nsjV8
GD+P/bnfl+qwkqjBmRgpAWOFF7GTstl+tCDp/DaCb0HHJdcU3jIF1jeTxbiK1mxc57cqQZsORFRKqB3D0M0wEZ9A9R7LdMmOfI04
2V2v4ajlBxy+0CaWb0wk6ZW/iEmB7zpq4ZZPwMv1BKhi+Yt0oNY9E24GePLBEGs5t7rReIDFD9zpPDwd1y8vU5zz5A4sTbB8IsPQ
WGb5ixBxioJnEbrp1hYNcQZJT8f1TJLmm93L2JN6oyRY9pkkwfbNJenwNIukoZv5WIW0O/t5Jslk8JUgT7YpUpRUTChV5S/8jXSc
Tru7QeD/93/+f3zQOA0=
"""
MODEL=load_model()

if __name__=="__main__":
    try:
        main()
    finally:
        SPEAKER.cancel()