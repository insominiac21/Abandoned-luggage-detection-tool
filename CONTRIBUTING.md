# Contributing to Airport Abandoned Luggage Detection System

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to this project.

## Code of Conduct

Be respectful and professional in all interactions.

## How to Contribute

### 1. Bug Reports
- Check existing issues first
- Include system info (OS, Python version)
- Provide reproducible steps
- Attach logs from `logs/app.log`

### 2. Feature Requests
- Clearly describe the use case
- Explain expected behavior
- Provide examples if applicable

### 3. Code Contributions

#### Setup Development Environment
```bash
git clone <repo>
cd airport-abandon-detector
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

#### Making Changes
1. Create a feature branch: `git checkout -b feature/your-feature`
2. Follow PEP 8 style guidelines
3. Add docstrings to functions
4. Test your changes locally
5. Commit with clear messages

#### Example Improvements
- [ ] Multi-camera support with zone-based alerts
- [ ] Person re-identification to track owners
- [ ] SMS/Email notifications
- [ ] GPU acceleration (CUDA optimization)
- [ ] Analytics dashboard with trends
- [ ] Mobile app for operators
- [ ] ONVIF camera integration
- [ ] Webhook support for integration

## Development Guidelines

### Code Style
- Follow PEP 8
- Use type hints where possible
- Maximum line length: 100 characters
- Write docstrings for all functions

### Testing
- Write tests for new features
- Run existing tests before submitting
- Include both happy path and edge cases

### Documentation
- Update README.md for user-facing changes
- Add docstrings to new functions
- Update config examples if needed

## Pull Request Process

1. Update README.md with any new features
2. Update config.yaml examples if adding new parameters
3. Ensure code follows style guidelines
4. Provide clear description of changes
5. Link related issues
6. Request review from maintainers

## Areas for Contribution

### High Priority
- [ ] GPU optimization (CUDA/cuDNN)
- [ ] Multi-camera support
- [ ] Database migration (SQLite → PostgreSQL)
- [ ] Webhook notifications

### Medium Priority
- [ ] Analytics dashboard
- [ ] Mobile operator app
- [ ] Person re-identification
- [ ] Camera calibration tool

### Lower Priority
- [ ] Alternative detector models (Faster RCNN, SSD)
- [ ] Alternative trackers (SORT, ByteTrack)
- [ ] Historical data visualization
- [ ] Internationalization (i18n)

## Architecture Notes

### Adding a New Feature

**Example: Email Alerts**

1. Update config.yaml:
```yaml
alerts:
  email_enabled: true
  smtp_server: "smtp.gmail.com"
  recipients: ["operator@airport.com"]
```

2. Create module: `app/email_notifier.py`
3. Integrate into alert_engine.py
4. Update README.md

### Modifying Alert Logic

The alert scoring formula is in `alert_engine.py`:
```python
score = (self.stationarity_weight * time_score +
         self.distance_weight * dist_score +
         self.confidence_weight * detection_confidence)
```

Adjust weights in `config.yaml` under `abandonment` section.

## Getting Help

- Check README.md first
- Review existing issues for solutions
- Look at logs in `logs/app.log`
- Test with demo video: `demo abandon bags.mp4`

## Questions?

Feel free to open an issue with the `question` label.

---

Thank you for contributing!
