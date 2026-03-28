from django.urls import path

from . import views

urlpatterns = [path("index.html", views.index, name="index"),
	             path('Recognized', views.Recognized, name="Recognized"),	      	       	
]
