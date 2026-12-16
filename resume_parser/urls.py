from django.contrib import admin
from django.urls import path, include
from django.conf.urls.static import static
from django.conf import settings

from resume import views as resume_views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('core.urls')),
    path('upload-resume/', include('resume.urls')),
    path('dashboard/', resume_views.dashboard, name='dashboard'),
    path('dashboard/data/', resume_views.dashboard_data, name='dashboard_data'),
    path('users/', include('users.urls')),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
