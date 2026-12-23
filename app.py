
import os
import uuid
from datetime import datetime
from difflib import SequenceMatcher

from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, abort
)

from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)

from werkzeug.security import (
    generate_password_hash, check_password_hash
)
from werkzeug.utils import secure_filename

from sqlalchemy.exc import IntegrityError

from PIL import Image, UnidentifiedImageError
import imagehash

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config


# ==================================================
# 1. FLASK CONFIGURATION
# ==================================================

app = Flask(__name__)
app.config.from_object(Config)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

print(
    "DATABASE TYPE:",
    "PostgreSQL"
    if app.config["SQLALCHEMY_DATABASE_URI"].startswith("postgresql")
    else "SQLite"
)

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."


# ==================================================
# 2. DATABASE MODELS
# ==================================================

class User(UserMixin, db.Model):

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(db.String(100), nullable=False)

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False,
        index=True
    )

    password = db.Column(db.String(255), nullable=False)


class Item(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    item_type = db.Column(db.String(20), nullable=False)

    name = db.Column(db.String(100), nullable=False)

    category = db.Column(db.String(50), nullable=False)

    color = db.Column(db.String(50), nullable=False)

    description = db.Column(db.Text, nullable=False)

    location = db.Column(db.String(150), nullable=False)

    item_date = db.Column(db.Date, nullable=False)

    image = db.Column(db.String(255))

    status = db.Column(db.String(30), default="Open")

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )


class Match(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    lost_item_id = db.Column(
        db.Integer,
        db.ForeignKey("item.id"),
        nullable=False
    )

    found_item_id = db.Column(
        db.Integer,
        db.ForeignKey("item.id"),
        nullable=False
    )

    score = db.Column(db.Float, nullable=False)

    status = db.Column(
        db.String(30),
        default="Suggested"
    )

    __table_args__ = (
        db.UniqueConstraint(
            "lost_item_id",
            "found_item_id",
            name="unique_item_match"
        ),
    )


# ==================================================
# 3. USER LOGIN MANAGEMENT
# ==================================================

@login_manager.user_loader
def load_user(user_id):

    try:
        return db.session.get(User, int(user_id))
    except (ValueError, TypeError):
        return None


# ==================================================
# 4. IMAGE FUNCTIONS
# ==================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in app.config["ALLOWED_EXTENSIONS"]
    )


def get_image_hash(filename):

    if not filename:
        return None

    path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    try:

        with Image.open(path) as img:

            return imagehash.phash(
                img.convert("RGB")
            )

    except (
        OSError,
        ValueError,
        UnidentifiedImageError
    ):
        return None


# ==================================================
# 5. TEXT SIMILARITY USING TF-IDF
# ==================================================

def text_similarity(text1, text2):

    text1 = (text1 or "").strip().lower()
    text2 = (text2 or "").strip().lower()

    if not text1 or not text2:
        return 0.0

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(
            [text1, text2]
        )

        score = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]

        return float(score) * 100

    except ValueError:
        return 0.0


# ==================================================
# 6. COMPARE LOST AND FOUND ITEMS
# ==================================================

def compare_items(lost, found):

    category_score = (
        100 if lost.category.strip().lower()
        == found.category.strip().lower()
        else 0
    )

    color_score = (
        100 if lost.color.strip().lower()
        == found.color.strip().lower()
        else SequenceMatcher(
            None,
            lost.color.lower(),
            found.color.lower()
        ).ratio() * 100
    )

    lost_text = (
        f"{lost.name} {lost.category} "
        f"{lost.color} {lost.description}"
    )

    found_text = (
        f"{found.name} {found.category} "
        f"{found.color} {found.description}"
    )

    description_score = text_similarity(
        lost_text,
        found_text
    )

    location_score = SequenceMatcher(
        None,
        lost.location.lower().strip(),
        found.location.lower().strip()
    ).ratio() * 100

    days_difference = abs(
        (lost.item_date - found.item_date).days
    )

    date_score = max(
        0,
        100 - days_difference * 10
    )

    lost_hash = get_image_hash(lost.image)
    found_hash = get_image_hash(found.image)

    if lost_hash is not None and found_hash is not None:

        image_score = max(
            0,
            100 - (lost_hash - found_hash) * 100 / 64
        )

    else:
        image_score = 0

    # If images are unavailable, redistribute
    # their weight across the other fields.
    if lost_hash is not None and found_hash is not None:

        final_score = (
            category_score * 0.20
            + color_score * 0.10
            + description_score * 0.30
            + location_score * 0.15
            + date_score * 0.10
            + image_score * 0.15
        )

    else:

        final_score = (
            category_score * (0.20 / 0.85)
            + color_score * (0.10 / 0.85)
            + description_score * (0.30 / 0.85)
            + location_score * (0.15 / 0.85)
            + date_score * (0.10 / 0.85)
        )

    return round(final_score, 2)


# ==================================================
# 7. FIND AND SAVE MATCHES
# ==================================================

def find_matches(item):

    if item.item_type == "Lost":

        opposite_items = Item.query.filter_by(
            item_type="Found",
            status="Open"
        ).all()

    else:

        opposite_items = Item.query.filter_by(
            item_type="Lost",
            status="Open"
        ).all()

    for other in opposite_items:

        # Do not skip same-user reports.
        # This also allows testing with one account.

        if item.item_type == "Lost":

            lost = item
            found = other

        else:

            lost = other
            found = item

        score = compare_items(lost, found)

        print(
            f"MATCH CHECK: Lost #{lost.id}, "
            f"Found #{found.id}, Score: {score}%"
        )

        if score >= 35:

            existing = Match.query.filter_by(
                lost_item_id=lost.id,
                found_item_id=found.id
            ).first()

            if existing:

                existing.score = score

            else:

                new_match = Match(
                    lost_item_id=lost.id,
                    found_item_id=found.id,
                    score=score,
                    status="Suggested"
                )

                db.session.add(new_match)

    db.session.commit()


# ==================================================
# 8. HOME PAGE
# ==================================================

@app.route("/")
def index():

    return render_template("index.html")


# ==================================================
# 9. USER REGISTRATION
# ==================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not all([
            name,
            email,
            password,
            confirm_password
        ]):

            flash("Please complete all fields.", "danger")
            return redirect(url_for("register"))

        if "@" not in email or "." not in email.split("@")[-1]:

            flash("Enter a valid email address.", "danger")
            return redirect(url_for("register"))

        if len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "danger"
            )
            return redirect(url_for("register"))

        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "danger"
            )
            return redirect(url_for("register"))

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:

            flash(
                "This email is already registered. Please log in.",
                "danger"
            )
            return redirect(url_for("login"))

        user = User(
            name=name,
            email=email,
            password=generate_password_hash(password)
        )

        try:

            db.session.add(user)
            db.session.commit()

            print("NEW USER REGISTERED:", user.email)

            flash(
                "Registration successful. Please log in.",
                "success"
            )

            return redirect(url_for("login"))

        except IntegrityError:

            db.session.rollback()

            flash(
                "This email is already registered.",
                "danger"
            )

        except Exception:

            db.session.rollback()

            app.logger.exception("Registration failed")

            flash(
                "Registration failed. Please try again.",
                "danger"
            )

    return render_template("register.html")


# ==================================================
# 10. USER LOGIN
# ==================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            login_user(user)

            flash("Login successful.", "success")

            print("USER LOGIN SUCCESS:", user.email)

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template("login.html")


# ==================================================
# 11. LOGOUT
# ==================================================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    flash("You have logged out.", "success")

    return redirect(url_for("index"))


# ==================================================
# 12. DASHBOARD
# ==================================================

@app.route("/dashboard")
@login_required
def dashboard():

    lost_count = Item.query.filter_by(
        user_id=current_user.id,
        item_type="Lost"
    ).count()

    found_count = Item.query.filter_by(
        user_id=current_user.id,
        item_type="Found"
    ).count()

    reports = Item.query.filter_by(
        user_id=current_user.id
    ).order_by(
        Item.created_at.desc()
    ).all()

    return render_template(
        "dashboard.html",
        lost_count=lost_count,
        found_count=found_count,
        reports=reports
    )


# ==================================================
# 13. REPORT LOST OR FOUND ITEMS
# ==================================================

@app.route("/report/<item_type>", methods=["GET", "POST"])
@login_required
def report(item_type):

    if item_type not in ["lost", "found"]:
        abort(404)

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        category = request.form.get("category", "").strip()
        color = request.form.get("color", "").strip()
        description = request.form.get("description", "").strip()
        location = request.form.get("location", "").strip()
        date_value = request.form.get("item_date", "")

        if not all([
            name,
            category,
            color,
            description,
            location,
            date_value
        ]):

            flash(
                "Please complete all required fields.",
                "danger"
            )
            return redirect(request.url)

        try:

            item_date = datetime.strptime(
                date_value,
                "%Y-%m-%d"
            ).date()

        except ValueError:

            flash("Invalid date.", "danger")
            return redirect(request.url)

        if item_date > datetime.utcnow().date():

            flash(
                "Date cannot be in the future.",
                "danger"
            )
            return redirect(request.url)

        image = request.files.get("image")
        filename = None

        if image and image.filename:

            if not allowed_file(image.filename):

                flash(
                    "Use PNG, JPG, JPEG or WEBP images.",
                    "danger"
                )
                return redirect(request.url)

            try:

                image.stream.seek(0)

                with Image.open(image.stream) as img:
                    img.verify()

                image.stream.seek(0)

            except (
                UnidentifiedImageError,
                OSError,
                ValueError
            ):

                flash("Invalid image file.", "danger")
                return redirect(request.url)

            safe_name = secure_filename(image.filename)

            filename = (
                f"{current_user.id}_"
                f"{uuid.uuid4().hex}_"
                f"{safe_name}"
            )

            image.save(
                os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    filename
                )
            )

        new_item = Item(
            user_id=current_user.id,
            item_type=item_type.capitalize(),
            name=name,
            category=category,
            color=color,
            description=description,
            location=location,
            item_date=item_date,
            image=filename,
            status="Open"
        )

        try:

            db.session.add(new_item)
            db.session.commit()

            print(
                f"ITEM SAVED: ID={new_item.id}, "
                f"TYPE={new_item.item_type}, "
                f"USER={current_user.id}"
            )

            find_matches(new_item)

            flash(
                "Report saved and matching completed.",
                "success"
            )

            return redirect(url_for("matches"))

        except Exception:

            db.session.rollback()

            app.logger.exception(
                "Report saving or matching failed"
            )

            flash(
                "Could not complete your report. "
                "Check the application logs.",
                "danger"
            )

            return redirect(request.url)

    return render_template(
        "report.html",
        item_type=item_type.capitalize()
    )


# ==================================================
# 14. DISPLAY MATCH RESULTS
# ==================================================

@app.route("/matches")
@login_required
def matches():

    user_items = Item.query.filter_by(
        user_id=current_user.id
    ).all()

    item_ids = [
        item.id for item in user_items
    ]

    match_data = []

    if item_ids:

        results = Match.query.filter(
            db.or_(
                Match.lost_item_id.in_(item_ids),
                Match.found_item_id.in_(item_ids)
            )
        ).order_by(
            Match.score.desc()
        ).all()

        for match in results:

            lost = db.session.get(
                Item,
                match.lost_item_id
            )

            found = db.session.get(
                Item,
                match.found_item_id
            )

            if not lost or not found:
                continue

            if lost.user_id == current_user.id:
                other_item = found
            else:
                other_item = lost

            owner = db.session.get(
                User,
                other_item.user_id
            )

            match_data.append({

                "lost": lost,
                "found": found,
                "other_item": other_item,
                "owner": owner,
                "score": match.score,
                "status": match.status

            })

    print(
        f"DISPLAYING {len(match_data)} MATCHES "
        f"FOR USER {current_user.id}"
    )

    return render_template(
        "matches.html",
        match_data=match_data
    )


# ==================================================
# 15. DATABASE INITIALIZATION
# ==================================================

with app.app_context():

    db.create_all()

    print("DATABASE TABLES INITIALIZED SUCCESSFULLY")


# ==================================================
# 16. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
