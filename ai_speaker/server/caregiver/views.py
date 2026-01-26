# backend/caregiver/views.py
from django.shortcuts import render

def caregiver_signup(request):
    return render(request, "caregiver_signup.html")

def caregiver_login(request):
    return render(request, "caregiver_login.html")

def caregiver_dashboard(request):
    return render(request, "caregiver_dashboard.html")
