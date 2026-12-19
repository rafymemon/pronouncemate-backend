# Pipeline/apps.py
from django.apps import AppConfig
import logging

logger = logging.getLogger(__name__)

class PipelineConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'Pipeline'

    def ready(self):
        """
        Called once when Django starts.
        Pre-loads all AI models into memory so first request is fast.

        Preloading runs when:
          * Django's runserver reloader child sets RUN_MAIN=true, or
          * LOAD_MODELS=1 is set in the environment — this is the Daphne
            path: `LOAD_MODELS=1 daphne core.asgi:application`
            (Daphne never sets RUN_MAIN, so without LOAD_MODELS the first
            /api/analyze/ request used to pay the full cold model load).
        It is skipped for management-only commands (migrate, check, shell,
        test, …) so those stay fast even with LOAD_MODELS=1 in .env.
        """
        import os
        import sys

        load_models = os.environ.get('LOAD_MODELS', '').strip().lower() in ('1', 'true', 'yes')
        if os.environ.get('RUN_MAIN') != 'true' and not load_models:
            return
        if len(sys.argv) > 1 and sys.argv[1] in {
            'migrate', 'makemigrations', 'check', 'shell', 'test',
            'collectstatic', 'createsuperuser', 'seed_scripts', 'showmigrations',
        }:
            logger.info('Pipeline: skipping model preload for management command %r', sys.argv[1])
            return

        try:
            logger.info('=== PronounceMate: Loading AI models ===')

            logger.info('Loading g2p-en and CMU Dict...')
            from Pipeline.g2p_module import g2p, cmu
            logger.info(f'  g2p-en loaded. CMU Dict: {len(cmu)} words.')

            logger.info('Loading Faster-Whisper (live + analyze)...')
            from Pipeline.whisper_asr import get_live_model, get_analyze_model
            get_live_model()      # tiny.en — used by the WS live-coloring path
            get_analyze_model()   # small.en — used by /api/analyze/
            logger.info('  Faster-Whisper (both models) loaded.')

            logger.info('Loading Wav2Vec2 phoneme model...')
            from Pipeline.wav2vec_phonemes import load_wav2vec
            load_wav2vec()
            logger.info('  Wav2Vec2 loaded.')

            logger.info('=== All models ready. Server accepting requests. ===')

        except Exception as e:
            logger.exception('Model loading failed — server will start but AI endpoints will error')