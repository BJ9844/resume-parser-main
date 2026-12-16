from django.db import models
from django.conf import settings

class Resume(models.Model):
    user       = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, related_name='resumes',null=True,blank=True)
    rawText    = models.TextField(blank=True)
    filePath   = models.FileField(upload_to='resume_pdfs/')
    fileType   = models.CharField(max_length=10, default='pdf')
    predicted_category = models.CharField(max_length=100, blank=True, default="")
    confidence_score = models.FloatField(default=0.0)
    # Which model produced predicted_category (the one the user had selected).
    model_key = models.CharField(max_length=40, blank=True, default="")
    uploadDate = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        owner = self.user.email if self.user else "Guest"
        return f"{owner} — {self.uploadDate}"


class Prediction(models.Model):
    """One model's reading of one version of a resume.

    Every upload stores one row per trained model (kind=upload), so models
    can be compared on the same story. Every "what-if" skill experiment adds
    a new row (kind=what_if) instead of overwriting, which gives the history
    shown on the dashboard.
    """

    KIND_UPLOAD = "upload"
    KIND_WHAT_IF = "what_if"
    KIND_CHOICES = [(KIND_UPLOAD, "Upload"), (KIND_WHAT_IF, "What-if experiment")]

    resume = models.ForeignKey(Resume, on_delete=models.CASCADE, related_name="predictions")
    # All rows created by one upload / one experiment share a run id.
    run = models.CharField(max_length=32, db_index=True)
    model_key = models.CharField(max_length=40)
    kind = models.CharField(max_length=10, choices=KIND_CHOICES, default=KIND_UPLOAD)
    selected_skills = models.JSONField(default=list, blank=True)
    top_predictions = models.JSONField(default=list, blank=True)
    explanation = models.JSONField(default=list, blank=True)
    top_label = models.CharField(max_length=150, blank=True, default="")
    top_confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self):
        return f"{self.model_key} → {self.top_label} ({self.kind})"

class Experience(models.Model):
    resume = models.ForeignKey(
        Resume,
        on_delete=models.CASCADE
    )
    jobTitle = models.CharField(max_length = 255,null=True,blank=True)
    companyName = models.CharField(max_length = 255,null=True,blank=True)
    startDate = models.DateField(null=True,blank=True)
    endDate = models.DateField(null=True,blank=True)
    description = models.TextField(null=True,blank=True)

    def __str__(self):
        return f"{self.jobTitle} at {self.companyName}"
    
class Education(models.Model):
    resume = models.ForeignKey(
        Resume,
        on_delete=models.CASCADE
    )
    institution = models.CharField(max_length=255,null=True,blank=True)
    degree = models.CharField(max_length=150,blank=True,null=True)
    fieldOfStudy = models.CharField(max_length=150,blank=True,null=True)
    graduationYear = models.IntegerField(null=True,blank=True)

    def __str__(self):
        return f"{self.degree} at {self.institution}"