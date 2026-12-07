"""
Authentication and User Session Management for Plant Disease Detection System.
Provides login, registration, session persistence, role-based access,
and sidebar profile management with multilingual support.
"""

import streamlit as st
from typing import Optional, Dict, Any

from database.db import verify_user_credentials, create_user
from utils.translations import t, render_language_bar, get_current_language

def is_authenticated() -> bool:
    """Check if the current user session is authenticated."""
    return st.session_state.get("authenticated", False)

def get_current_user() -> Optional[Dict[str, Any]]:
    """Retrieve the logged in user dictionary, or None."""
    return st.session_state.get("user", None)

def login_user(user_dict: Dict[str, Any]):
    """Set session state to authenticated with the user profile."""
    st.session_state["authenticated"] = True
    st.session_state["user"] = user_dict

def logout_user():
    """Clear user session and force page reload."""
    st.session_state["authenticated"] = False
    st.session_state["user"] = None
    st.rerun()

def render_user_profile_sidebar():
    """Renders user profile badge and logout button in the sidebar."""
    if is_authenticated():
        user = get_current_user()
        if user:
            st.sidebar.markdown("---")
            role_color = "#059669" if user.get("role") == "Admin" else "#2563eb"
            role_label = user.get("role", "Farmer")
            
            st.sidebar.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:12px; margin-bottom:10px; box-shadow:0 2px 4px rgba(0,0,0,0.04);">
                <div style="display:flex; align-items:center; gap:10px;">
                    <span style="font-size:1.8rem;">👨‍🌾</span>
                    <div>
                        <strong style="color:#111827; font-size:0.95rem;">{user.get('full_name', 'User')}</strong><br/>
                        <span style="color:#6b7280; font-size:0.8rem;">@{user.get('username')}</span>
                        <span style="background:{role_color}; color:white; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:10px; margin-left:6px;">{role_label}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.sidebar.button(f"🚪 {t('logout_btn')}", key="btn_sidebar_logout", use_container_width=True):
                logout_user()

def render_login_page():
    """Renders the standalone login and registration portal."""
    render_language_bar()

    col_center = st.columns([1, 2, 1])[1]
    with col_center:
        st.markdown(f"""
        <div style="text-align:center; margin-bottom:1.5rem;">
            <div style="font-size:3rem; margin-bottom:0.2rem;">🌱</div>
            <h2 style="color:#064e3b; margin:0; font-weight:800;">{t('login_title')}</h2>
            <p style="color:#4b5563; font-size:0.92rem; margin-top:0.4rem;">{t('login_subtitle')}</p>
        </div>
        """, unsafe_allow_html=True)

        tab_login, tab_register = st.tabs([t("tab_login"), t("tab_register")])

        # ------------------ TAB 1: LOGIN ------------------
        with tab_login:
            # Quick fill preset buttons
            st.markdown(f"<p style='font-size:0.82rem; font-weight:600; color:#4b5563; margin-bottom:4px;'>⚡ {t('demo_credentials')}:</p>", unsafe_allow_html=True)
            col_d1, col_d2, col_d3 = st.columns(3)
            with col_d1:
                if st.button("👨‍🌾 Farmer", key="fill_farmer", use_container_width=True):
                    st.session_state["login_user_input"] = "farmer"
                    st.session_state["login_pass_input"] = "farmer123"
            with col_d2:
                if st.button("🛡️ Admin", key="fill_admin", use_container_width=True):
                    st.session_state["login_user_input"] = "admin"
                    st.session_state["login_pass_input"] = "admin123"
            with col_d3:
                if st.button("🧑‍🌾 Ramu", key="fill_ramu", use_container_width=True):
                    st.session_state["login_user_input"] = "ramu"
                    st.session_state["login_pass_input"] = "ramu123"

            with st.form("login_form", clear_on_submit=False):
                username_val = st.session_state.get("login_user_input", "")
                password_val = st.session_state.get("login_pass_input", "")

                username = st.text_input(t("username"), value=username_val, placeholder="e.g. farmer or admin", key="f_username")
                password = st.text_input(t("password"), value=password_val, type="password", placeholder="••••••••", key="f_password")

                submit_login = st.form_submit_button(t("login_btn"), type="primary", use_container_width=True)

                if submit_login:
                    if not username or not password:
                        st.error("Please enter both username and password.")
                    else:
                        user = verify_user_credentials(username, password)
                        if user:
                            login_user(user)
                            st.success(f"Welcome back, {user['full_name']}!")
                            st.rerun()
                        else:
                            st.error("Invalid username or password. Please check your credentials.")

        # ------------------ TAB 2: REGISTER ------------------
        with tab_register:
            with st.form("register_form"):
                reg_name = st.text_input(t("full_name"), placeholder="e.g. Ramesh Kumar", key="r_fullname")
                reg_username = st.text_input(t("username"), placeholder="Choose a unique username", key="r_username")
                reg_email = st.text_input(t("email"), placeholder="name@example.com", key="r_email")
                reg_password = st.text_input(t("password"), type="password", placeholder="Create secure password", key="r_password")
                reg_role = st.selectbox(t("role"), ["Farmer", "Agronomist / Researcher", "Agricultural Extension Officer"], index=0, key="r_role")

                submit_register = st.form_submit_button(t("register_btn"), type="primary", use_container_width=True)

                if submit_register:
                    if not reg_name or not reg_username or not reg_password:
                        st.error("Please fill in all required fields (Full Name, Username, and Password).")
                    elif len(reg_password) < 4:
                        st.error("Password must be at least 4 characters long.")
                    else:
                        created = create_user(
                            username=reg_username,
                            password=reg_password,
                            full_name=reg_name,
                            email=reg_email,
                            role=reg_role
                        )
                        if created:
                            user = verify_user_credentials(reg_username, reg_password)
                            if user:
                                login_user(user)
                                st.success("🎉 Account created successfully! Logging you in...")
                                st.rerun()
                        else:
                            st.error(f"Username '{reg_username}' is already taken. Please choose another username.")

def require_auth():
    """
    Guards a page requiring login.
    If the user is not authenticated, renders the login page and halts execution.
    """
    if not is_authenticated():
        render_login_page()
        st.stop()
    else:
        # If authenticated, render profile in sidebar
        render_user_profile_sidebar()
