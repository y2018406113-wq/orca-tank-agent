"""Arena Summit v2. Duel: sniper. Multiplayer and submission default: barrage."""
import heapq
import math
from collections import defaultdict, deque

DUEL_TYPE = "sniper"
CROWD_TYPE = "barrage"
H = 1.0 / 15.0

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def clamp(x, lo=-1.0, hi=1.0):
    return min(hi, max(lo, x))

class Map:
    def __init__(self, arena):
        self.cx = arena['width'] / 2
        self.cy = arena['height'] / 2
        self.hexagonal = arena.get('shape') == 'hexagon'
        self.bins = defaultdict(list)
        for w in arena['walls']:
            x,y=w['x1'],w['y1']
            dx,dy=w['x2']-x,w['y2']-y
            seg=(x,y,dx,dy,dx*dx+dy*dy)
            for i in range(int((min(x,x+dx)-22)//64),int((max(x,x+dx)+22)//64)+1):
                for j in range(int((min(y,y+dy)-22)//64),int((max(y,y+dy)+22)//64)+1):
                    self.bins[i,j].append(seg)
        self.nodes={n['id']:n for n in arena['nodes']}
        self.route={}
        # Connect the true center to navigation nodes with a tank-width approach.
        distance={}; q=[]
        for ident,n in self.nodes.items():
            d=math.hypot(n['x']-self.cx,n['y']-self.cy)
            if d<180 and self.clear(n['x'],n['y'],self.cx,self.cy,16):
                distance[ident]=d;self.route[ident]=None;heapq.heappush(q,(d,ident))
        while q:
            d,i=heapq.heappop(q)
            if distance[i]!=d:continue
            n=self.nodes[i]
            for j in n['neighbors']:
                b=self.nodes[j];cost=d+math.hypot(n['x']-b['x'],n['y']-b['y'])
                if cost<distance.get(j,1e15):
                    distance[j]=cost;self.route[j]=i;heapq.heappush(q,(cost,j))
        self.entrances={}
        self.wp=None
        self.lastxy=None

    def nearby(self,x,y):
        return self.bins.get((int(x//64),int(y//64)),())

    def contact(self,x,y,r):
        for ox,oy,dx,dy,ss in self.nearby(x,y):
            f=clamp(((x-ox)*dx+(y-oy)*dy)/ss,0,1)
            nx=x-ox-f*dx;ny=y-oy-f*dy
            d2=nx*nx+ny*ny
            if d2<r*r:
                d=math.sqrt(d2)
                if d<1e-7:return -dy/math.sqrt(ss),dx/math.sqrt(ss),r
                return nx/d,ny/d,r-d
        return None

    def clear(self,x,y,tx,ty,r):
        length=math.hypot(tx-x,ty-y)
        k=max(1,math.ceil(length/max(6,r)))
        return all(self.contact(x+(tx-x)*j/k,y+(ty-y)*j/k,r+1) is None for j in range(1,k+1))

    def waypoint(self,x,y):
        if self.wp and self.lastxy and math.hypot(x-self.lastxy[0],y-self.lastxy[1])<24 and math.hypot(x-self.wp[0],y-self.wp[1])>19:return self.wp
        self.lastxy=(x,y)
        if math.hypot(x-self.cx,y-self.cy)<240 and self.clear(x,y,self.cx,self.cy,16):
            self.wp=(self.cx,self.cy);return self.wp
        choices=sorted((math.hypot(n['x']-x,n['y']-y),i) for i,n in self.nodes.items() if i in self.route)
        if not choices:
            return (self.cx,self.cy)
        node=next((i for _,i in choices[:8] if self.clear(x,y,self.nodes[i]['x'],self.nodes[i]['y'],15)),choices[0][1])
        n=self.nodes[node];self.wp=(n['x'],n['y'])
        for _ in range(6):
            node=self.route[node]
            if node is None:break
            n=self.nodes[node]
            if not self.clear(x,y,n['x'],n['y'],16):break
            self.wp=(n['x'],n['y'])
        return self.wp

    def entrance(self,x,y,foe,tick):
        # Look at the first visible section on the opponent's route to the center.
        # Cache for half a second and invalidate after either tank moves a tank width.
        fx,fy=foe['x'],foe['y']
        cached=self.entrances.get(foe['id'])
        if cached:
            until,ox,oy,ofx,ofy,answer=cached
            if tick<until and abs(x-ox)+abs(y-oy)<24 and abs(fx-ofx)+abs(fy-ofy)<32:
                return answer
        nearby=sorted((math.hypot(n['x']-fx,n['y']-fy),i) for i,n in self.nodes.items() if i in self.route)
        node=next((i for _,i in nearby[:5] if self.clear(fx,fy,self.nodes[i]['x'],self.nodes[i]['y'],15)),None)
        start=(fx,fy);answer=None
        for _ in range(10):
            if node is None:break
            n=self.nodes[node];end=(n['x'],n['y'])
            if (math.hypot(end[0]-x,end[1]-y)<300 and self.clear(x,y,*end,5)):
                hidden,seen=start,end
                for _ in range(4):
                    midpoint=((hidden[0]+seen[0])/2,(hidden[1]+seen[1])/2)
                    if self.clear(x,y,*midpoint,5):seen=midpoint
                    else:hidden=midpoint
                if math.hypot(seen[0]-x,seen[1]-y)>30:answer=seen
                break
            start=end;node=self.route[node]
        self.entrances[foe['id']]=(tick+28,x,y,fx,fy,answer)
        return answer

    def gauge(self,x,y):
        dx, dy = abs(x/self.cx-1), abs(y/self.cy-1)
        return max(dy, dx + dy/2) if self.hexagonal else max(dx, dy)

class Forecast:
    def __init__(self):
        self.prev=None;self.history=deque();self.loss=[12.]*5

    def predict(self,p,tick,horizon):
        x,y,a=p['x'],p['y'],p['angle']
        if self.prev is None:self.prev=(x,y,a,tick-4)
        ox,oy,oa,ot=self.prev
        dt=max(H,(tick-ot)/60)
        vx=(x-ox)/dt;vy=(y-oy)/dt
        fac=min(1,p['moveSpeed']/max(1,math.hypot(vx,vy)));vx*=fac;vy*=fac
        v=vx*math.cos(a)+vy*math.sin(a)
        omega=clamp(wrap(a-oa)/dt,-p['turnSpeed'],p['turnSpeed'])
        self.prev=(x,y,a,tick)
        while self.history and self.history[0][0]<=tick:
            _,old=self.history.popleft()
            self.loss=[.91*l+.09*min(100,math.hypot(bx-x,by-y)) for l,(bx,by) in zip(self.loss,old)]
        def paths(t):
            out=[(x,y),(x+t*vx,y+t*vy)]
            for mode in range(3):
                px,py,ang=x,y,a
                for j in range(6):
                    rot=omega
                    if mode==2:
                        dest=math.atan2(world.cy-py,world.cx-px)+(math.pi if v<0 else 0)
                        rot=clamp(5*wrap(dest-ang),-p['turnSpeed'],p['turnSpeed'])
                    ang+=rot*t/6
                    speed=v*(math.exp(-5*j*t/6) if mode==1 else 1)
                    px+=speed*t/6*math.cos(ang);py+=speed*t/6*math.sin(ang)
                out.append((px,py))
            return out
        if tick%12==0:self.history.append((tick+36,paths(.6)))
        weights=[math.exp(-(l-min(self.loss))/5) for l in self.loss]
        points=paths(horizon)
        return tuple(sum(w*p[i] for w,p in zip(weights,points))/sum(weights) for i in (0,1))

def bullet_paths(bullets,me):
    # The public snapshot omits the bounce count. A fresh bullet can have
    # at most this many additional bounces, even if its earlier path is unknown.
    bounce_limits={'sniper':2,'assault':3}
    steps=[[] for _ in range(10)]
    for b in bullets:
        x,y,vx,vy=b['x'],b['y'],b['vx'],b['vy']
        if math.hypot(x-me['x'],y-me['y'])>270:continue
        age=b['age']; own=b['ownerId']==me['id']; bounced=False
        bounce_left=bounce_limits.get(b.get('tankType'),100)
        disappeared=False
        for i in range(10):
            if age+(i+1)*H>=10:break
            for _ in range(3):
                x+=vx*H/3;y+=vy*H/3
                collision=world.contact(x,y,5)
                if collision:
                    nx,ny,depth=collision;x+=nx*(depth+.001);y+=ny*(depth+.001)
                    dot=vx*nx+vy*ny
                    if dot<0:
                        bounce_left-=1
                        if bounce_left<0:
                            disappeared=True
                            break
                        vx-=2*dot*nx;vy-=2*dot*ny;bounced=True
            if disappeared:break
            if not own or bounced or age+(i+1)*H>=.25:steps[i].append((x,y,1.0))
    return steps

def first_action(me,aim,goal,hold,hazards,now,zone,capture):
    x,y,a=me['x'],me['y'],me['angle']
    gx,gy=goal;dist=math.hypot(x-gx,y-gy)
    dest=math.atan2(gy-y,gx-x)
    rev=abs(wrap(dest-a))>math.pi/2
    follow=wrap(dest+(math.pi if rev else 0)-a)
    normal=(0 if hold or dist<8 else ((-1 if rev else 1)*max(0,math.cos(follow))),clamp((wrap(aim-a) if hold else follow)/(me['turnSpeed']*H)))
    if not any(hazards) and not hold:return normal
    candidates=[normal,(0,clamp(wrap(aim-a)/(me['turnSpeed']*H)))]
    if any(hazards):
        candidates.extend((m,r) for m in (-1,1) for r in (-1,0,1))
    best=float('inf'); best_action=normal
    for move,turn in candidates:
        px,py,ang=x,y,a; risk=0; last_out=me.get('outsideSeconds',0)>0
        for j,threats in enumerate(hazards):
            # Turn pulses last up to three decisions; the plan is reconsidered each decision.
            if j<3:ang+=turn*me['turnSpeed']*H
            nx=px+move*me['moveSpeed']*math.cos(ang)*H
            ny=py+move*me['moveSpeed']*math.sin(ang)*H
            wall=world.contact(nx,ny,16)
            if wall:
                xx,yy,d=wall;nx+=xx*d;ny+=yy*d
            px,py=nx,ny
            for bx,by,w in threats:
                d=math.hypot(bx-px,by-py)
                if d<35:risk+=w*(35-d)*(2 if d<22 else .25)/(1+j*.07)
            scale=clamp((zone['endSeconds']-now-(j+1)*H)/(zone['endSeconds']-zone['startSeconds']),0,1)
            outside=scale<=0 or world.gauge(px,py)>scale
            if outside:risk+=5 if last_out else 120
            last_out=outside
        # A fraction of a hit is never worth completing the pickup.
        if capture is not None:
            cx,cy,radius,progress=capture
            distance=math.hypot(px-cx,py-cy)
            risk+=.5*max(0,distance-radius)
            if progress and distance>radius:risk+=3*progress
        score=risk+(.7*abs(wrap(ang-aim))+.02*math.hypot(px-x,py-y) if hold else .07*math.hypot(px-gx,py-gy))
        if score<best:best=score;best_action=(move,turn)
    return best_action

def evasion_hits(foe,travel,origin,angle,speed):
    hits=0
    for direction,turn in [(0,0),(1,0),(-1,0),(1,1),(-1,-1)]:
        x,y,a=foe['x'],foe['y'],foe['angle']
        # The foe can react on its next decision. Test closest approach during flight.
        closest=1e8
        for j in range(1,1+int(15*min(1.5,travel+.3))):
            if j>=2:
                a+=turn*foe['turnSpeed']*H
                nx=x+direction*foe['moveSpeed']*math.cos(a)*H
                ny=y+direction*foe['moveSpeed']*math.sin(a)*H
                wall=world.contact(nx,ny,16)
                if wall:
                    xx,yy,d=wall;nx+=xx*d;ny+=yy*d
                x,y=nx,ny
            d=38+speed*j*H
            bx=origin[0]+math.cos(angle)*d;by=origin[1]+math.sin(angle)*d
            closest=min(closest,math.hypot(x-bx,y-by))
        if closest<21:hits+=1
    return hits

world = None
tracks = {}
last_target = None

def target_info(me, foes, bullets, tick):
    """Use temporary IDs to keep histories separate even when sight lines change."""
    global last_target
    x,y=me['x'],me['y']
    options=[]
    for foe in foes:
        dx,dy=foe['x']-x,foe['y']-y
        distance=math.hypot(dx,dy)
        travel=max(0,(distance-38)/me['bulletSpeed'])
        ident=foe['id']
        if ident not in tracks:tracks[ident]=Forecast()
        predicted=tracks[ident].predict(foe,tick,min(1.1,travel))
        aim=math.atan2(predicted[1]-y,predicted[0]-x)
        visible=distance<440 and world.clear(x,y,foe['x'],foe['y'],5)
        score=distance + (0 if visible else 180)
        if visible:score+=15*abs(wrap(aim-me['angle']))
        if visible and distance<285 and len(foes)>1:
            if foe['hp']==1:score-=60
            elif foe['hp']==2:score-=20
            # Only count third-party shots already moving into the target's hit circle.
            # Avoid committing to a last hit if another projectile would arrive first.
            for b in bullets:
                if b['ownerId'] in (me['id'],ident):continue
                rx,ry=foe['x']-b['x'],foe['y']-b['y']
                if abs(rx)+abs(ry)>90:continue
                vx,vy=b['vx'],b['vy']
                t_hit=(rx*vx+ry*vy)/max(1,vx*vx+vy*vy)
                if 0<t_hit<min(.24,travel) and math.hypot(rx-vx*t_hit,ry-vy*t_hit)<13:
                    if world.clear(b['x'],b['y'],foe['x'],foe['y'],5):
                        score+=70 if foe['hp']==1 else -25
                        break
        if ident==last_target:score-=22
        options.append((score,foe,distance,travel,aim,visible))
    _,foe,dist,travel,aim,direct=min(options,key=lambda v:v[0])
    last_target=foe['id']
    return foe,dist,travel,aim,direct,options

def next_shot(me, bullets, tick):
    """Find the first physics frame in this four-frame batch on which fire is ready."""
    own=[b for b in bullets if b['ownerId']==me['id']]
    if len(own)>=me['maxBullets']:return None
    birth=max([round(tick-b['age']*60) for b in own]+[last_shot])
    delay=max(1,birth+10-tick+1)
    return delay if delay<=4 else None

def shot_controls(me,foe,aim,move,turn,frame):
    # Turning, moving and firing all happen within the four-frame action.
    # Keep the evasive move and compare the original turn with a turn to intercept.
    x,y,a=me['x'],me['y'],me['angle']
    dist=math.hypot(foe['x']-x,foe['y']-y)
    duration=frame/60
    projected=max(0,dist-38)/me['bulletSpeed']
    distance=38+me['bulletSpeed']*(projected+1/60)
    tx=x+dist*math.cos(aim);ty=y+dist*math.sin(aim)
    px=x+move*me['moveSpeed']*duration*math.cos(a)
    py=y+move*me['moveSpeed']*duration*math.sin(a)
    best=turn;best_miss=1e9
    aim_turn=clamp(wrap(math.atan2(ty-py,tx-px)-a)/(duration*me['turnSpeed']))
    for rotation in (turn,aim_turn):
        ang=a+rotation*me['turnSpeed']*duration
        miss=math.hypot(px+distance*math.cos(ang)-tx,py+distance*math.sin(ang)-ty)
        if miss<best_miss-1:
            best_miss=miss;best=rotation
    return best,best_miss

last_shot=-100
placement_track = None

def placement_target(me,foes,bullets,tick):
    """Keep the nearest threat in view. Switch for a quick follow-up only when already lined up."""
    x,y=me['x'],me['y']
    chosen=min(foes,key=lambda p:math.hypot(p['x']-x,p['y']-y))
    for other in foes:
        if other is chosen or other['hp'] not in (1,2):continue
        dx,dy=other['x']-x,other['y']-y
        distance=math.hypot(dx,dy)
        if distance>145 or abs(wrap(math.atan2(dy,dx)-me['angle']))>min(.15,17/max(32,distance)):continue
        flight=max(0,(distance-38)/me['bulletSpeed'])
        incoming=False
        for b in bullets:
            if b['ownerId'] in (me['id'],other['id']):continue
            rx,ry=other['x']-b['x'],other['y']-b['y']
            if abs(rx)+abs(ry)>90:continue
            vx,vy=b['vx'],b['vy']
            impact=(rx*vx+ry*vy)/max(1,vx*vx+vy*vy)
            if 0<impact<min(.24,flight) and math.hypot(rx-vx*impact,ry-vy*impact)<13:
                if world.clear(b['x'],b['y'],other['x'],other['y'],5):incoming=True;break
        if other['hp']-int(incoming)==1 and world.clear(x,y,other['x'],other['y'],5):
            chosen=other;break
    dx,dy=chosen['x']-x,chosen['y']-y
    dist=math.hypot(dx,dy)
    travel=max(0,(dist-38)/me['bulletSpeed'])
    tx,ty=placement_track.predict(chosen,tick,min(1.1,travel))
    aim=math.atan2(ty-y,tx-x)
    visible=dist<420 and world.clear(x,y,chosen['x'],chosen['y'],5)
    return chosen,dist,travel,aim,visible,[(0,chosen,dist,travel,aim,visible)]

def combat_action(me, foes, target, aim, base, paths, obs, ammo, shot_frame):
    """Compare the next input against incoming rounds and legal enemy firing angles."""
    x, y, a = me['x'], me['y'], me['angle']
    target_dist = math.hypot(target['x']-x, target['y']-y)
    if target_dist > 245:
        return None
    speed, rotation = me['moveSpeed'], me['turnSpeed']
    tick = obs['tick']
    seen = []
    for foe in foes:
        dx, dy = x-foe['x'], y-foe['y']
        distance = math.hypot(dx, dy)
        if distance > 240 or not world.clear(x,y,foe['x'],foe['y'],5):
            continue
        own = [b for b in obs['bullets'] if b['ownerId'] == foe['id']]
        if len(own) >= foe['maxBullets']:
            continue
        ready = max(0., 10/60-min((b['age'] for b in own),default=1.))
        seen.append((foe, ready))
    if not seen:
        return None
    aim_turn = clamp(wrap(aim-a)/(rotation*H))
    options=[base,(0,aim_turn)]
    for move in (-1,1):
        for turn in (aim_turn,-1,0,1):
            opt=(move,turn)
            if opt not in options:options.append(opt)
    best_cost = float('inf')
    selected = base
    z=obs['zone']; time=obs['time']
    for move,turn in options:
        px,py,ang=x,y,a
        cost=0.
        seen_risks=[0.]*len(seen)
        hit_risk=0.
        # Predict 0.53 s. Keep steering toward aim after the initial turn pulse.
        for j in range(8):
            if j<3:ang+=turn*rotation*H
            else:ang+=clamp(wrap(aim-ang),-rotation*H,rotation*H)
            px+=move*speed*math.cos(ang)*H
            py+=move*speed*math.sin(ang)*H
            wall=world.contact(px,py,16)
            if wall:
                nx,ny,d=wall;px+=nx*d;py+=ny*d
            dt=(j+1)*H
            for bx,by,w in paths[j]:
                if w<.99:continue
                gap=math.hypot(bx-px,by-py)
                if gap<34:
                    hit_risk+=max(0,28-gap)*1.6/(1+j*.20)
            scale=clamp((z['endSeconds']-time-dt)/(z['endSeconds']-z['startSeconds']),0,1)
            if scale>0 and world.gauge(px,py)>scale and me['outsideSeconds']==0:
                cost+=16/(j+1)
            for k,(foe,ready) in enumerate(seen):
                ex,ey=foe['x'],foe['y']
                dx,dy=px-ex,py-ey
                distance=math.hypot(dx,dy)
                bearing=math.atan2(dy,dx)
                # A projectile arriving now had to leave the muzzle earlier.
                launch=dt-max(0.,distance-38)/foe['bulletSpeed']
                if launch < ready-.035:continue
                turn_needed=abs(wrap(bearing-foe['angle']))
                margin=turn_needed-foe['turnSpeed']*max(0.,launch)-math.asin(min(.95,21/max(22.,distance)))
                risk=clamp(1-margin/.38,0,1)/(1+2*max(0.,launch))
                seen_risks[k]=max(seen_risks[k],risk)
            # Reward useful alignment early while committing to the selected movement.
            off=abs(wrap(aim-ang))
            cost+=min(2.,off)*(.9 if ammo else .2)/(1+.16*j)
        cost+=hit_risk+sum(seen_risks)*18
        cost+=.018*math.hypot(px-world.cx,py-world.cy)
        if shot_frame and ammo:
            ang0=a+turn*rotation*shot_frame/60
            miss=abs(wrap(aim-ang0))*max(32,target_dist)
            cost+=min(25.,miss)*.34
        if cost<best_cost:
            best_cost,selected=cost,(move,turn)
    return selected

def intercept(me, target, memory, frame, move):
    """Solve for a near-term intercept with the target's measured velocity."""
    x,y,a=me['x'],me['y'],me['angle']
    vx,vy=memory.get(target['id'],(0.,0.))
    delay=frame/60
    px=x+move*me['moveSpeed']*delay*math.cos(a)
    py=y+move*me['moveSpeed']*delay*math.sin(a)
    dx,dy=target['x']-px,target['y']-py
    distance=math.hypot(dx,dy)
    flight=max(0.,distance-38)/me['bulletSpeed']
    for _ in range(3):
        t=min(.65,delay+flight)
        tx=dx+vx*t;ty=dy+vy*t
        flight=max(0.,math.hypot(tx,ty)-38)/me['bulletSpeed']
    return math.atan2(ty,tx),math.hypot(tx,ty)

positions={}
velocities={}

def center_post(me, foes, observation):
    """Choose a reachable point behind cover after claiming the single center bonus."""
    global cached_post, previous_post_tick
    x,y=me['x'],me['y'];tick=observation['tick'];z=observation['zone']
    if tick-previous_post_tick<24 and cached_post is not None:
        return cached_post
    previous_post_tick=tick
    cx,cy=world.cx,world.cy
    ends=z['endSeconds'];time=observation['time']
    scale=clamp((ends-time-3)/(ends-z['startSeconds']),0,1)
    post_radius=min(105, .7*min(cx,cy)*scale)
    close=tuple(q for q in foes if math.hypot(q['x']-cx,q['y']-cy)<470)
    if not close or post_radius<18:
        cached_post=(cx,cy)
        return cached_post
    options=[(cx,cy),(x,y)]
    if cached_post:options.append(cached_post)
    for mul in (.56,1):
        for h in range(8):
            angle=h*math.pi/4
            options.append((cx+math.cos(angle)*post_radius*mul,cy+math.sin(angle)*post_radius*mul))
    best_cost=float('inf');best=(cx,cy)
    for px,py in options:
        if math.hypot(px-cx,py-cy)>post_radius+1 or world.gauge(px,py)>scale:
            continue
        if not world.clear(x,y,px,py,16):continue
        visibility=[]
        for q in close:
            dx,dy=px-q['x'],py-q['y'];distance=math.hypot(dx,dy)
            if distance>360 or not world.clear(px,py,q['x'],q['y'],5):continue
            aimed=abs(wrap(math.atan2(dy,dx)-q['angle']))
            visibility.append(max(0,300-distance)*(.25+.55*max(0,1-aimed)))
        # A single distant sight line is useful. Multiple close sight lines are costly.
        cost=sum(visibility)+max(0,len(visibility)-1)*35
        cost+=.13*math.hypot(px-x,py-y)+.09*math.hypot(px-cx,py-cy)
        if cached_post and math.hypot(px-cached_post[0],py-cached_post[1])<10:cost-=5
        if cost<best_cost:best_cost=cost;best=px,py
    cached_post=best
    return best

cached_post=None
previous_post_tick=-100

def skirmish(me, enemies, paths, now, zone, frame, remaining):
    """Pick a visible opponent and compare forward, reverse and stationary firing stances."""
    x,y,a=me['x'],me['y'],me['angle']
    targets=[]
    for foe in enemies:
        dx,dy=foe['x']-x,foe['y']-y;dist=math.hypot(dx,dy)
        if dist>465 or not world.clear(x,y,foe['x'],foe['y'],5):continue
        bearing,r=intercept(me,foe,velocities,frame or 2,0)
        angle=abs(wrap(bearing-a))
        targets.append((dist+min(5,foe['hp'])*18+angle*30,foe,bearing,dist))
    if not targets:return None
    _,foe,bearing,dist=min(targets,key=lambda v:v[0])
    vx,vy=velocities.get(foe['id'],(0.,0.));fx,fy=foe['x'],foe['y']
    ex,ey=math.cos(foe['angle']),math.sin(foe['angle'])
    # At close range, stay on the side of the enemy with the longer turn to make.
    flank=1 if ex*(y-fy)-ey*(x-fx)>0 else -1
    best=1e9
    for move in (-1.,0.,1.):
        for offset in (0.,flank*.72,-flank*.72):
            px,py,pa=x,y,a;cost=0.;first=0.
            for j in range(9):
                t=(j+1)*H
                tx,ty=fx+vx*t,fy+vy*t
                d=math.hypot(tx-px,ty-py);lead=clamp((d-38)/me['bulletSpeed'],0,.75)
                aim=math.atan2(ty+vy*lead-py,tx+vx*lead-px)
                turn=clamp(wrap(aim+(offset if j<4 else 0)-pa)/(me['turnSpeed']*H))
                if j==0:first=turn
                pa+=turn*me['turnSpeed']*H
                px+=move*me['moveSpeed']*math.cos(pa)*H;py+=move*me['moveSpeed']*math.sin(pa)*H
                wall=world.contact(px,py,16)
                if wall:
                    nx,ny,p=wall;px+=nx*p;py+=ny*p
                for bx,by,w in paths[j]:
                    if w<.9:continue
                    near=math.hypot(bx-px,by-py)
                    cost+=max(0.,28-near)*1.35/(1+.18*j)
                hit_angle=abs(wrap(math.atan2(py-ty,px-tx)-foe['angle']))
                ready=max(0.,t-max(0.,d-38)/foe['bulletSpeed'])
                if d<180:
                    cost+=max(0.,.47-hit_angle+ready*foe['turnSpeed'])*3
                delta=abs(wrap(aim-pa))
                cost+=min(1.,delta)*2.1
                if dist>100:cost+=.024*max(0,d-55)
                else:cost+=.028*abs(d-55)
                scale=clamp((zone['endSeconds']-now-t)/(zone['endSeconds']-zone['startSeconds']),0,1)
                if world.gauge(px,py)>scale and scale>0:cost+=7.
            if cost<best:best=cost;chosen=(move,first)
    move,turn=chosen
    aim,range_=intercept(me,foe,velocities,frame or 2,move)
    ang=a+turn*me['turnSpeed']*(frame or 2)/60
    error=abs(wrap(aim-ang))
    fire=remaining>0 and error*max(32,range_)<19 and (remaining>=2 or dist<145)
    return dict(turn=turn,move=move,fire=bool(fire))


def agent(observation,configuration):
    global world,tracks,last_target,last_shot,placement_track,positions,velocities
    global cached_post,previous_post_tick
    tick=observation['tick'];me=observation['self'];players=observation['players']
    if tick==0:cached_post=None;previous_post_tick=-100
    conservative=len(players)==4
    # The generated center style is public. On natural six-player maps retain the
    # established central route. The two structured layouts use alternate posts.
    structured_six = len(players)==6 and observation['map'].get('centerStyle') in ('layered','outward')
    close_control = len(players)==2 or structured_six
    if world is None or tick==0:
        positions={};velocities={}
        world=Map(observation['map']);tracks={};last_target=None;last_shot=-100;placement_track=Forecast()
    if observation['phase']=='preparation':
        wanted=DUEL_TYPE if len(players)==2 else CROWD_TYPE
        return {'tankType':wanted} if me['canChangeTankType'] and me['tankType']!=wanted else {}
    foes=[p for p in players if p['alive'] and p['id']!=me['id']]
    if not foes:return {}
    if close_control:
        for other in foes:
            ident=other['id'];prev=positions.get(ident)
            if prev and tick>prev[2]:
                dt=(tick-prev[2])/60;vx=(other['x']-prev[0])/dt;vy=(other['y']-prev[1])/dt
                factor=min(1.,other['moveSpeed']/max(1.,math.hypot(vx,vy)))
                velocities[ident]=(vx*factor,vy*factor)
            positions[ident]=(other['x'],other['y'],tick)
    x,y,a=me['x'],me['y'],me['angle'];now=observation['time']
    choose=placement_target if conservative else target_info
    foe,dist,travel,aim,direct,options=choose(me,foes,observation['bullets'],tick)
    zone=observation['zone']
    slack=zone['endSeconds']-(zone['endSeconds']-zone['startSeconds'])*world.gauge(x,y)-now
    hold=direct and (dist<135 or slack>10) and slack>2
    goal=world.waypoint(x,y)
    if direct and dist>155 and slack>12 and math.hypot(x-world.cx,y-world.cy)<140:
        goal=(foe['x'],foe['y']);hold=False
    if not direct and math.hypot(x-world.cx,y-world.cy)<12:
        hold=True
        if not conservative and dist<430:
            entry=world.entrance(x,y,foe,tick)
            if entry:aim=math.atan2(entry[1]-y,entry[0]-x)
    paths=bullet_paths(observation['bullets'],me)
    for _,enemy,enemy_dist,_,_,visible in options:
        if not visible or enemy_dist>=225 or (enemy is not foe and enemy_dist>130):continue
        ea=enemy['angle'];ca,sa=math.cos(ea),math.sin(ea)
        # A likely next shot from each nearby barrel, discounted against observed bullets.
        for i,step in enumerate(paths):
            lead=38+enemy['bulletSpeed']*(i+1)*H
            step.append((enemy['x']+ca*lead,enemy['y']+sa*lead,.35))
    pickup=observation.get('capacityPickup')
    capture=None
    if pickup and pickup['available']:
        radius=observation['rules'].get('capacityPickupContactDistance',20)
        distance=math.hypot(x-pickup['x'],y-pickup['y'])
        progress=me.get('capacityPickupContactTicks',0)/max(1,pickup['holdTicks'])
        # Only divert when the route is short and a duel or exposed crossing won't cost HP.
        if distance<80 and slack>1 and (not direct or dist>215) and (not conservative or progress>=.8):
            if world.clear(x,y,pickup['x'],pickup['y'],16):
                goal=(pickup['x'],pickup['y']);hold=distance<=radius-2 or progress>0
                capture=(*goal,radius,progress)
    radius_to_center=math.hypot(x-world.cx,y-world.cy)
    if structured_six and pickup and not pickup['available'] and radius_to_center<180:
        goal=center_post(me,foes,observation)
        walk=math.hypot(x-goal[0],y-goal[1])
        hold=walk<18 or (direct and dist<115 and walk<42)
    move,turn=first_action(me,aim,goal,hold,paths,now,zone,capture)
    angle=a+turn*me['turnSpeed']/60
    remaining=me['maxBullets']-sum(b['ownerId']==me['id'] for b in observation['bullets'])
    reserve=1 if me['maxBullets']<=5 else 3
    finish=foe['hp']==1 and len(foes)>1 and (not conservative or dist<145)
    fire=(direct and remaining>0 and abs(wrap(aim-angle))<min(.42,19/max(32,dist))
          and (dist<155 or remaining>reserve or finish))
    if fire:
        coverage=evasion_hits(foe,travel,(x,y),angle,me['bulletSpeed'])
        required=2 if remaining>reserve or finish else 3
        fire=coverage>=required or dist<68
    frame=next_shot(me,observation['bullets'],tick)
    if not conservative and frame and direct and dist<165 and (not any(observation['bullets']) or dist<110 or finish):
        rotation,miss=shot_controls(me,foe,aim,move,turn,frame)
        if miss<16:
            turn=rotation;fire=True
    if close_control and direct and dist<215:
        aim_close,distance=intercept(me,foe,velocities,frame or 1,move)
        action=combat_action(me,foes,foe,aim_close,(move,turn),paths,observation,remaining,frame)
        if action is not None:
            move,turn=action
        if frame:
            aim_close,distance=intercept(me,foe,velocities,frame,move)
            predicted_angle=a+turn*me['turnSpeed']*frame/60
            error=wrap(aim_close-predicted_angle)
            narrow=math.asin(min(.9,17/max(32.,distance)))
            if abs(error)<narrow and (dist<145 or remaining>1):
                fire=True
            elif abs(error)>1.8*narrow:
                fire=False
    if len(players)==2:
        duel=skirmish(me,foes,paths,now,zone,frame,remaining)
        if duel is not None:
            move,turn,fire=duel['move'],duel['turn'],duel['fire']
    if fire and frame:last_shot=tick+frame-1
    return {'move':move,'turn':turn,'fire':bool(fire)}
