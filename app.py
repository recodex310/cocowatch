# app.py - Main Flask application for CocoWatch
# Run: python app.py then open http://127.0.0.1:5000

from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from models import db, User, CaptureRecord, ImageResult
from datetime import datetime
from collections import defaultdict
import numpy as np, os, uuid

app = Flask(__name__)
app.secret_key = 'cocowatch-secret-2025'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///cocowatch.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXT   = {'jpg','jpeg','png'}
IMG_SIZE      = 224
MODEL_PATH    = 'model.h5'
LABELS        = {0:'abnormal', 1:'healthy'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Loading model...")
cnn_model = load_model(MODEL_PATH)
print("Model loaded!")

def allowed_file(fn):
    return '.' in fn and fn.rsplit('.',1)[1].lower() in ALLOWED_EXT

def predict_image(fp):
    # Load original image to check dimensions
    img_raw = image.load_img(fp)
    img_array_full = image.img_to_array(img_raw) / 255.0
    h, w, _ = img_array_full.shape

    # If the image is small, do a normal single prediction
    if h <= IMG_SIZE or w <= IMG_SIZE:
        img = image.load_img(fp, target_size=(IMG_SIZE, IMG_SIZE))
        arr = np.expand_dims(image.img_to_array(img)/255.0, axis=0)
        pred = cnn_model.predict(arr, verbose=0)[0][0]
        idx = 1 if pred >= 0.5 else 0
        conf = float(pred) if idx == 1 else float(1 - pred)
        return LABELS[idx], round(conf * 100, 1)

    # WIDE SHOT LOGIC: Scan the image in tiles
    step = 160  # Overlap step (smaller = more detailed but slower)
    abnormal_hits = 0
    total_tiles = 0
    
    # 
    for y in range(0, h - IMG_SIZE, step):
        for x in range(0, w - IMG_SIZE, step):
            tile = img_array_full[y:y+IMG_SIZE, x:x+IMG_SIZE]
            tile = np.expand_dims(tile, axis=0)
            
            pred = cnn_model.predict(tile, verbose=0)[0][0]
            if pred < 0.5: # Model thinks this tile is abnormal
                abnormal_hits += 1
            total_tiles += 1

    # Calculate results based on how many "sick spots" were found
    abnormal_pct = (abnormal_hits / total_tiles) if total_tiles > 0 else 0
    
    # If more than 15% of the wide shot contains sick leaves, mark the whole shot abnormal
    final_idx = 0 if abnormal_pct > 0.15 else 1 
    final_conf = abnormal_pct if final_idx == 0 else (1 - abnormal_pct)
    
    return LABELS[final_idx], round(final_conf * 100, 1)

def get_risk(a_pct):
    if a_pct >= 50: return 'High'
    if a_pct >= 25: return 'Medium'
    return 'Low'

def admin_required(f):
    from functools import wraps
    @wraps(f)
    def dec(*a,**kw):
        if not current_user.is_authenticated or current_user.role!='admin':
            return redirect(url_for('login'))
        return f(*a,**kw)
    return dec

with app.app_context():
    db.create_all()
    if not User.query.filter_by(role='admin').first():
        db.session.add(User(
            first_name='Admin', last_name='DA',
            email='admin@da.gov.ph',
            password=generate_password_hash('admin123'),
            employee_id='DA-ADMIN-001', position='System Administrator',
            city='Negros Occidental', role='admin', status='approved'
        ))
        db.session.commit()
        print("Admin created: admin@da.gov.ph / admin123")

# ── AUTH ─────────────────────────────────────────────────────────
@app.context_processor
def inject_now():
    from datetime import datetime
    return {'now': datetime.utcnow()}
    
@app.route('/')
def index(): return redirect(url_for('login'))

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        user = User.query.filter_by(email=request.form.get('email')).first()
        if not user or not check_password_hash(user.password, request.form.get('password')):
            flash('Invalid email or password.','error')
            return render_template('login.html')
        if user.status=='pending':
            flash('Your account is pending admin approval.','warning')
            return render_template('login.html')
        if user.status=='rejected':
            flash('Your account was rejected. Contact admin.','error')
            return render_template('login.html')
        login_user(user)
        return redirect(url_for('admin_dashboard') if user.role=='admin' else url_for('dashboard'))
    return render_template('login.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method=='POST':
        email = request.form.get('email')
        eid   = request.form.get('employee_id')
        if User.query.filter_by(email=email).first():
            flash('Email already registered.','error')
            return render_template('register.html')
        if User.query.filter_by(employee_id=eid).first():
            flash('Employee ID already registered.','error')
            return render_template('register.html')
        fn = request.form.get('first_name')
        ln = request.form.get('last_name')
        db.session.add(User(
            first_name=fn, last_name=ln, email=email,
            password=generate_password_hash(request.form.get('password')),
            employee_id=eid, position=request.form.get('position'),
            city=request.form.get('city'), role='officer', status='pending'
        ))
        db.session.commit()
        session['pending_name'] = f"{fn} {ln}"
        session['pending_city'] = request.form.get('city')
        return redirect(url_for('pending'))
    return render_template('register.html')

@app.route('/pending')
def pending():
    return render_template('pending.html',
        name=session.get('pending_name',''),
        city=session.get('pending_city',''))

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ── OFFICER ───────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role=='admin': return redirect(url_for('admin_dashboard'))
    recs          = CaptureRecord.query.filter_by(user_id=current_user.id).order_by(CaptureRecord.captured_at.desc()).all()
    total_images  = sum(r.total_images   for r in recs)
    total_healthy = sum(r.healthy_count  for r in recs)
    total_abnormal= sum(r.abnormal_count for r in recs)
    h_pct = round(total_healthy /total_images*100,1) if total_images else 0
    a_pct = round(total_abnormal/total_images*100,1) if total_images else 0
    monthly = defaultdict(lambda:{'healthy':0,'abnormal':0})
    for r in recs:
        k=r.captured_at.strftime('%b')
        monthly[k]['healthy']  +=r.healthy_count
        monthly[k]['abnormal'] +=r.abnormal_count
    risk_recs = sorted(recs, key=lambda r:r.abnormal_pct, reverse=True)[:5]
    return render_template('dashboard.html',
        records=recs[:5], total_images=total_images,
        healthy_pct=h_pct, abnormal_pct=a_pct,
        risk_records=risk_recs, monthly=dict(monthly),
        total_healthy=total_healthy, total_abnormal=total_abnormal)

@app.route('/capture', methods=['GET','POST'])
@login_required
def capture():
    if request.method=='POST':
        sector = request.form.get('sector')
        notes  = request.form.get('notes','')
        files  = request.files.getlist('images')
        if not files or not sector:
            flash('Select a sector and upload at least one image.','error')
            return redirect(url_for('capture'))
        rec = CaptureRecord(user_id=current_user.id, sector=sector, notes=notes)
        db.session.add(rec)
        db.session.flush()
        h=0; a=0
        for f in files:
            if f and allowed_file(f.filename):
                ext = f.filename.rsplit('.',1)[1].lower()
                fn  = f"{uuid.uuid4().hex}.{ext}"
                fp  = os.path.join(UPLOAD_FOLDER, fn)
                f.save(fp)
                label, conf = predict_image(fp)
                db.session.add(ImageResult(record_id=rec.id, filename=fn, label=label, confidence=conf))
                if label=='healthy': h+=1
                else: a+=1
        t    = h+a
        h_p  = round(h/t*100,1) if t else 0
        a_p  = round(a/t*100,1) if t else 0
        rec.total_images=t; rec.healthy_count=h; rec.abnormal_count=a
        rec.healthy_pct=h_p; rec.abnormal_pct=a_p; rec.risk_level=get_risk(a_p)
        db.session.commit()
        flash(f'Done! {t} images — Healthy: {h_p}% | Abnormal: {a_p}%','success')
        return redirect(url_for('records'))
    return render_template('capture.html')

@app.route('/records')
@login_required
def records():
    recs = CaptureRecord.query.filter_by(user_id=current_user.id).order_by(CaptureRecord.captured_at.desc()).all()
    return render_template('records.html', records=recs)

@app.route('/reports')
@login_required
def reports():
    recs = CaptureRecord.query.filter_by(user_id=current_user.id).all()
    monthly = defaultdict(lambda:{'healthy':0,'abnormal':0,'total':0})
    sector_data = defaultdict(lambda:{'healthy':0,'abnormal':0,'total':0})
    for r in recs:
        k=r.captured_at.strftime('%B %Y')
        monthly[k]['healthy']  +=r.healthy_count
        monthly[k]['abnormal'] +=r.abnormal_count
        monthly[k]['total']    +=r.total_images
        sector_data[r.sector]['healthy']  +=r.healthy_count
        sector_data[r.sector]['abnormal'] +=r.abnormal_count
        sector_data[r.sector]['total']    +=r.total_images
    return render_template('reports.html', monthly=dict(monthly), sector_data=dict(sector_data))

# ── ADMIN ─────────────────────────────────────────────────────────
@app.route('/admin')
@login_required
@admin_required
def admin_dashboard():
    officers = User.query.filter_by(role='officer',status='approved').all()
    pending  = User.query.filter_by(role='officer',status='pending').all()
    all_recs = CaptureRecord.query.all()
    total_images  = sum(r.total_images  for r in all_recs)
    total_healthy = sum(r.healthy_count for r in all_recs)
    h_pct = round(total_healthy/total_images*100,1) if total_images else 0
    city_data = defaultdict(lambda:{'healthy':0,'abnormal':0,'total':0,'officer':''})
    monthly   = defaultdict(lambda:{'healthy':0,'abnormal':0})
    for r in all_recs:
        c=r.officer.city
        city_data[c]['healthy']  +=r.healthy_count
        city_data[c]['abnormal'] +=r.abnormal_count
        city_data[c]['total']    +=r.total_images
        city_data[c]['officer']   =r.officer.full_name()
        k=r.captured_at.strftime('%b')
        monthly[k]['healthy']  +=r.healthy_count
        monthly[k]['abnormal'] +=r.abnormal_count
    return render_template('admin_dashboard.html',
        officers=officers, pending_count=len(pending),
        total_images=total_images, healthy_pct=h_pct,
        city_data=dict(city_data), monthly=dict(monthly),
        total_cities=len(city_data))

@app.route('/admin/pending')
@login_required
@admin_required
def admin_pending():
    return render_template('admin_pending.html',
        pending  = User.query.filter_by(role='officer',status='pending').order_by(User.created_at.desc()).all(),
        approved = User.query.filter_by(role='officer',status='approved').order_by(User.created_at.desc()).limit(10).all(),
        rejected = User.query.filter_by(role='officer',status='rejected').order_by(User.created_at.desc()).limit(5).all())

@app.route('/admin/approve/<int:uid>')
@login_required
@admin_required
def approve_user(uid):
    u=User.query.get_or_404(uid); u.status='approved'; db.session.commit()
    flash(f'{u.full_name()} approved.','success')
    return redirect(url_for('admin_pending'))

@app.route('/admin/reject/<int:uid>')
@login_required
@admin_required
def reject_user(uid):
    u=User.query.get_or_404(uid); u.status='rejected'; db.session.commit()
    flash(f'{u.full_name()} rejected.','error')
    return redirect(url_for('admin_pending'))

@app.route('/admin/officers')
@login_required
@admin_required
def admin_officers():
    return render_template('admin_officers.html',
        officers=User.query.filter_by(role='officer').order_by(User.created_at.desc()).all())

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
