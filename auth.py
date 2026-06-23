"""
auth.py — Authentication & Session Management
===============================================
Handles login, logout, session, and route protection.

Usage in server.py:
  from auth import login_required, admin_required, get_current_user
"""

from functools import wraps
from flask import session, redirect, url_for, jsonify, request


# ══════════════════════════════════════════════════════════
#  SESSION HELPERS
# ══════════════════════════════════════════════════════════
def get_current_user() -> dict | None:
    """Returns current logged-in user dict from session, or None."""
    if "user_id" not in session:
        return None
    return {
        "id"      : session.get("user_id"),
        "username": session.get("username"),
        "role"    : session.get("role"),
        "email"   : session.get("email"),
    }


def login_user(user: dict):
    """Stores user info in session after successful login."""
    session["user_id"]  = user["id"]
    session["username"] = user["username"]
    session["role"]     = user["role"]
    session["email"]    = user["email"]
    session.permanent   = True   # persists across browser restart


def logout_user():
    """Clears the session."""
    session.clear()


def is_logged_in() -> bool:
    """Returns True if user is logged in."""
    return "user_id" in session


def is_admin() -> bool:
    """Returns True if current user is admin."""
    return session.get("role") == "admin"


# ══════════════════════════════════════════════════════════
#  DECORATORS — protect routes
# ══════════════════════════════════════════════════════════
def login_required(f):
    """
    Decorator — redirects to login page if not logged in.
    Use on any route that requires authentication.

    Usage:
        @app.route("/dashboard")
        @login_required
        def dashboard():
            ...
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        if not is_logged_in():
            # API routes → return JSON error
            if request.path.startswith("/api/"):
                return jsonify({
                    "success": False,
                    "error"  : "Authentication required",
                    "redirect": "/login"
                }), 401
            # Page routes → redirect to login
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """
    Decorator — requires admin role.
    Redirects to home if engineer tries to access admin pages.

    Usage:
        @app.route("/admin/users")
        @admin_required
        def admin_users():
            ...
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        if not is_logged_in():
            if request.path.startswith("/api/"):
                return jsonify({
                    "success": False,
                    "error"  : "Authentication required"
                }), 401
            return redirect(url_for("login_page"))

        if not is_admin():
            if request.path.startswith("/api/"):
                return jsonify({
                    "success": False,
                    "error"  : "Admin access required"
                }), 403
            return redirect(url_for("analyze_page"))

        return f(*args, **kwargs)
    return decorated
