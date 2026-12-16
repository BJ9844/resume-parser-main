from django.urls import path
from . import views

urlpatterns = [
    path('', views.upload_resume, name='upload_resume'),
    path('update-prediction/', views.update_prediction, name='update_prediction'),
    path('compare/', views.compare, name='compare_models'),
    path('models/', views.models_list, name='models_list'),
    path('generate/', views.generate, name='generate_reading'),
]
