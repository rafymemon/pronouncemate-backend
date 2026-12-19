# Generated 2026-11-14 — backend audit fix H1/H2 (manual migration).
# Extends PhonemeError choices with the pipeline's 'minor' and 'accent'
# types, and widens expected/spoken so joined phoneme lists fit.

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('api', '0015_emailotp'),
    ]

    operations = [
        migrations.AlterField(
            model_name='phonemeerror',
            name='error_type',
            field=models.CharField(choices=[('substitution', 'Substitution'), ('omission', 'Omission'), ('insertion', 'Insertion'), ('skipped', 'Skipped Word'), ('minor', 'Minor'), ('accent', 'Accent Variant')], max_length=20),
        ),
        migrations.AlterField(
            model_name='phonemeerror',
            name='expected',
            field=models.CharField(blank=True, help_text='Expected phoneme', max_length=100),
        ),
        migrations.AlterField(
            model_name='phonemeerror',
            name='spoken',
            field=models.CharField(blank=True, max_length=100, null=True),
        ),
    ]
