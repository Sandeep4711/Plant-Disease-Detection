"""
Unit Tests for Authentication, Password Hashing, and User Database Management.
"""

import pytest
import streamlit as st
from database.db import hash_password, verify_user_credentials, create_user, init_db
from utils.auth import is_authenticated, login_user, logout_user, get_current_user

def test_password_hashing():
    p1 = hash_password("secret123")
    p2 = hash_password("secret123")
    p3 = hash_password("different_password")

    assert isinstance(p1, str)
    assert len(p1) == 64  # SHA-256 length
    assert p1 == p2
    assert p1 != p3

def test_default_seeded_users():
    init_db()
    # Test farmer account
    farmer_user = verify_user_credentials("farmer", "farmer123")
    assert farmer_user is not None
    assert farmer_user["username"] == "farmer"
    assert farmer_user["role"] == "Farmer"

    # Test admin account
    admin_user = verify_user_credentials("admin", "admin123")
    assert admin_user is not None
    assert admin_user["username"] == "admin"
    assert admin_user["role"] == "Admin"

    # Test invalid password
    invalid_login = verify_user_credentials("farmer", "wrong_password")
    assert invalid_login is None

    # Test nonexistent user
    unknown_login = verify_user_credentials("nonexistent_user", "password")
    assert unknown_login is None

def test_create_new_user():
    import uuid
    random_username = f"testuser_{uuid.uuid4().hex[:6]}"
    
    # First creation should succeed
    success = create_user(
        username=random_username,
        password="test_password_456",
        full_name="Test Farmer",
        email="test@farmer.com",
        role="Farmer"
    )
    assert success is True

    # Duplicate username should fail gracefully
    duplicate = create_user(
        username=random_username,
        password="another_password",
        full_name="Duplicate Farmer"
    )
    assert duplicate is False

    # Verify newly created user can log in
    new_user = verify_user_credentials(random_username, "test_password_456")
    assert new_user is not None
    assert new_user["username"] == random_username
    assert new_user["full_name"] == "Test Farmer"

def test_auth_session_state():
    st.session_state["authenticated"] = False
    st.session_state["user"] = None
    assert is_authenticated() is False
    assert get_current_user() is None

    # Test login
    dummy_user = {"username": "tester", "full_name": "Test User", "role": "Farmer"}
    login_user(dummy_user)
    assert is_authenticated() is True
    assert get_current_user() == dummy_user
