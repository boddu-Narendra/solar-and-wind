from flask import Flask, render_template_string, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-secret-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///renewables.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(50), nullable=False, default='planner')

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Project(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    region = db.Column(db.String(120), nullable=False)
    description = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(50), nullable=False, default='Planned')
    owner_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)


with app.app_context():
    db.create_all()


def render_page(title, content):
    return render_template_string('''
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>{{ title }}</title>
        <style>
            :root { --bg:#07111f; --panel:#101c2e; --accent:#22c55e; --accent2:#38bdf8; --text:#f8fafc; --muted:#94a3b8; --border:rgba(255,255,255,0.12); }
            * { box-sizing: border-box; }
            body {
                margin: 0; font-family: Arial, sans-serif; background: linear-gradient(135deg, var(--bg), #10213a 55%, #1d4ed8);
                color: var(--text); min-height: 100vh;
            }
            .shell { max-width: 1100px; margin: 0 auto; padding: 24px; }
            .topbar {
                display: flex; justify-content: space-between; align-items: center; padding: 16px 20px; border: 1px solid var(--border);
                border-radius: 16px; background: rgba(16,28,46,0.8); backdrop-filter: blur(10px); margin-bottom: 22px;
            }
            .brand { font-size: 1.2rem; font-weight: 700; }
            .nav a { color: var(--text); text-decoration: none; margin-left: 14px; padding: 8px 10px; border-radius: 999px; }
            .nav a:hover { background: rgba(56,189,248,0.14); }
            .card {
                background: linear-gradient(145deg, rgba(16,28,46,0.96), rgba(12,20,34,0.95)); border: 1px solid var(--border);
                border-radius: 22px; padding: 28px; box-shadow: 0 10px 35px rgba(0,0,0,0.28);
            }
            h1, h2 { margin-top: 0; }
            .hero { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 20px; align-items: center; }
            .badge { display: inline-block; background: linear-gradient(90deg, var(--accent), var(--accent2)); color: #03210f; padding: 7px 12px; border-radius: 999px; font-weight: 700; font-size: 0.9rem; margin-bottom: 10px; }
            .muted { color: var(--muted); }
            .grid { display: grid; gap: 14px; }
            input, select, textarea, button {
                width: 100%; padding: 12px 14px; border-radius: 12px; border: 1px solid var(--border); margin-top: 8px; font-size: 1rem;
            }
            input, select, textarea { background: #0d1729; color: var(--text); }
            button {
                background: linear-gradient(90deg, var(--accent), var(--accent2)); color: #04131f; font-weight: 700; border: none; cursor: pointer;
            }
            button:hover { transform: translateY(-1px); }
            .panel { background: rgba(255,255,255,0.04); border: 1px solid var(--border); padding: 14px; border-radius: 14px; margin-top: 12px; }
            .pill { color: var(--accent2); font-weight: 700; }
            .project { padding: 10px 0; border-bottom: 1px solid rgba(255,255,255,0.08); }
            .project:last-child { border-bottom: none; }
            @media (max-width: 800px) { .hero { grid-template-columns: 1fr; } }
        </style>
    </head>
    <body>
        <div class="shell">
            <nav class="topbar">
                <div class="brand">🌞🌬️ Renewable Intelligence</div>
                <div class="nav">
                    <a href="/">Home</a>
                    {% if 'user_id' not in session %}
                    <a href="/register">Register</a>
                    <a href="/login">Login</a>
                    {% else %}
                    <a href="/dashboard">Dashboard</a>
                    <a href="/logout">Logout</a>
                    {% endif %}
                    <a href="/projects">Projects</a>
                </div>
            </nav>
            <div class="card">
                <h1>{{ title }}</h1>
                {{ content|safe }}
            </div>
        </div>
    </body>
    </html>
    ''', title=title, content=content)


@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    content = '''
    <div class="hero">
        <div>
            <div class="badge">AI-powered deployment planning</div>
            <h2>Solar & Wind Deployment Intelligence Platform</h2>
            <p class="muted">Explore high-potential renewable sites with geospatial insight, weather awareness, and guided project planning in a single workspace.</p>
            <div class="grid">
                <a href="/register"><button type="button">Create account</button></a>
                <a href="/login"><button type="button">Sign in</button></a>
            </div>
        </div>
    </div>
    '''
    return render_page('Welcome', content)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        role = request.form.get('role', 'planner')

        if User.query.filter((User.username == username) | (User.email == email)).first():
            return 'User already exists', 400

        user = User(username=username, email=email, role=role)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        session['user_id'] = user.id
        session['username'] = user.username
        session['role'] = user.role
        return redirect(url_for('dashboard'))

    content = '''
    <div class="panel">
        <h2>Create account</h2>
        <form method="post">
            <input name="username" placeholder="Username" required>
            <input name="email" placeholder="Email" required>
            <input name="password" placeholder="Password" required>
            <select name="role">
                <option value="planner">Planner</option>
                <option value="analyst">Analyst</option>
                <option value="admin">Admin</option>
            </select>
            <button type="submit">Register</button>
        </form>
    </div>
    '''
    return render_page('Register', content)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and user.check_password(request.form['password']):
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            return redirect(url_for('dashboard'))
        return 'Invalid credentials', 401

    content = '''
    <div class="panel">
        <h2>Login</h2>
        <form method="post">
            <input name="username" placeholder="Username" required>
            <input name="password" placeholder="Password" required>
            <button type="submit">Login</button>
        </form>
    </div>
    '''
    return render_page('Login', content)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))


@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    username = session.get('username', 'User')
    content = '''
    <div class="hero">
        <div>
            <div class="badge">Planning workspace</div>
            <h2>Dashboard</h2>
            <p class="muted">Welcome, {{ username }}</p>
            <p class="muted">Your role: {{ role }}</p>
            <div class="grid">
                <a href="/projects"><button type="button">View Projects</button></a>
                <a href="/logout"><button type="button">Logout</button></a>
            </div>
        </div>
        <div class="panel">
            <h3>Next actions</h3>
            <div class="project"><span class="pill">▶</span> Review site opportunities</div>
            <div class="project"><span class="pill">▶</span> Compare renewable locations</div>
            <div class="project"><span class="pill">▶</span> Prepare deployment recommendations</div>
        </div>
    </div>
    '''
    return render_page('Dashboard', render_template_string(content, username=username, role=session.get('role')))


@app.route('/projects', methods=['GET', 'POST'])
def projects():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        project = Project(
            name=request.form['name'],
            region=request.form['region'],
            description=request.form['description'],
            status=request.form.get('status', 'Planned'),
            owner_id=session['user_id']
        )
        db.session.add(project)
        db.session.commit()
        return redirect(url_for('projects'))

    projects_list = Project.query.filter_by(owner_id=session['user_id']).all()
    form = '''
    <div class="panel">
        <h2>Create Project</h2>
        <form method="post">
            <input name="name" placeholder="Project name" required>
            <input name="region" placeholder="Region" required>
            <textarea name="description" placeholder="Description" required></textarea>
            <input name="status" placeholder="Status" value="Planned">
            <button type="submit">Save</button>
        </form>
    </div>
    <div class="panel">
        <h2>Your Projects</h2>
    '''
    for project in projects_list:
        form += f'<div class="project"><strong>{project.name}</strong> — {project.region} <span class="muted">({project.status})</span></div>'
    form += '</div>'
    return render_page('Projects', form)


def create_app():
    return app


if __name__ == '__main__':
    app.run(debug=True)
